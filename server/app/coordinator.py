"""Round-based local-SGD coordinator (DiLoCo-style).

Each round: workers fetch the current weights plus one data shard, train for
`local_steps`, and upload only the weight change. The server checks each change
against a held-out batch, pays credits for accepted work, keeps a running sum,
and when enough updates arrive applies the averaged change with Nesterov
momentum to produce the next round's weights."""
import logging, math, re, secrets, threading, time
import torch
from hive_core import models, recipes, weights, data
from hive_core.signing import sha256

LEASE_S = 20 * 60
ROUND_TIMEOUT_S = 25 * 60
VAL_BATCH = 16
log = logging.getLogger("hive.coordinator")


class JobState:
    """Round state. Leases and the running sum of accepted updates are also saved, so a
    server restart doesn't throw away work people are doing or have done."""

    def __init__(self):
        self.leases = {}       # task_id -> {pub, shard, round, expires}
        self.sum = None        # running sum of accepted deltas
        self.count = 0
        self.started = time.time()
        self.base = None       # (round, model) cache
        self.val = None        # (round, base_val_loss)
        self.val_batch = None


class Coordinator:
    def __init__(self, store, blobs, ledger):
        self.on_done = None  # called when a job finishes (main.py refunds unspent credits)
        self.on_work = None  # called for each accepted update (main.py keeps running totals)
        self.s, self.b, self.ledger = store, blobs, ledger
        self.state: dict[str, JobState] = {}
        self.lock = threading.RLock()
        torch.set_num_threads(2)

    # ---------- helpers ----------
    def st(self, jid):
        if jid not in self.state:
            st = self.state[jid] = JobState()
            job = self.s.get("jobs", jid) or {}
            st.leases = {k: v for k, v in ((l["id"], l) for l in self.s.all("leases") if l.get("job") == jid)}
            p = job.get("partial")
            if p and p.get("round") == job.get("round"):
                raw = self.b.get(p["blob"])
                if raw:
                    st.sum, st.count = weights.load(raw), p["count"]
        return self.state[jid]

    def _drop_lease(self, tid):
        self.s.delete("leases", tid)

    def blob(self, name):
        return self.b.get(name)

    def dataset(self, job):
        return self.s.get("datasets", job["recipe"]["dataset"])

    def base_model(self, job):
        st = self.st(job["id"])
        if st.base and st.base[0] == job["round"]:
            return st.base[1]
        m = models.build(job["recipe"]["arch"], job["recipe"]["config"])
        weights.apply(m, weights.load(self.blob(job["weights_blob"])))
        m.eval()
        st.base = (job["round"], m)
        return m

    def val_batch(self, job):
        st = self.st(job["id"])
        if st.val_batch is None:
            ds = self.dataset(job)
            if not ds or not ds.get("val_shard"):
                raise ValueError("the dataset has no test data yet")
            shard = data.open_shard(ds["kind"], self.blob(ds["val_shard"]["blob"]), job["recipe"])
            st.val_batch = shard.batch(VAL_BATCH, torch.Generator().manual_seed(1234), "cpu")
        return st.val_batch

    @torch.no_grad()
    def val_loss(self, m, job):
        return float(m.loss(self.val_batch(job)))

    # ---------- job lifecycle ----------
    def start_job(self, job):
        """Create round-0 weights for an approved job."""
        torch.manual_seed(int(sha256(job["id"].encode())[:8], 16))
        m = models.build(job["recipe"]["arch"], job["recipe"]["config"])
        raw = weights.dump(m)
        m.eval()
        vl = self.val_loss(m, job)  # first, so a dataset without test data fails before anything changes
        name = f"jobs/{job['id']}/r0.safetensors"
        self.b.put(name, raw)
        job.update(status="running", round=0, weights_blob=name, weights_sha=sha256(raw), started=int(time.time()),
                   momentum_blob=None, cursor=0, history=[], samples=[])
        job["history"].append({"round": 0, "val_loss": round(vl, 4), "updates": 0, "t": int(time.time())})
        self.s.put("jobs", job["id"], job)

    def pick_job(self, ram_mb, exclude=(), archs=None):
        """Every project is treated the same; there are no special ones. Order:
        1. network operations (verification, evaluation, screening), at most OPS_SHARE_CAP;
        2. funded projects (credits from whoever proposed it, or donated by anyone) train
           first, sharing computers by credits left, until those credits are spent;
        3. everything else shares the remaining computers by votes (recipes.commons_shares).
        Within a tier the project furthest below its share gets the next computer.
        Nobody, including the owner, gets priority for their own research."""
        now = time.time()
        running = [j for j in self.s.all("jobs") if j.get("status") == "running"]
        live = {j["id"]: sum(1 for l in self.st(j["id"]).leases.values() if l["round"] == j["round"] and l["expires"] > now)
                for j in running}
        total = sum(live.values()) or 1
        ops_live = sum(live[j["id"]] for j in running if j.get("kind") == "ops")
        ops_ok = ops_live / total < recipes.OPS_SHARE_CAP or ops_live == 0
        funded = {j["id"]: recipes.credits_left(j) for j in running if j.get("kind") != "ops" and recipes.credits_left(j) > 0}
        ftot = sum(funded.values()) or 1
        fshare = {k: v / ftot for k, v in funded.items()}
        vshare = self.vote_shares()
        flive = sum(live[k] for k in fshare) + 1  # counting the computer asking now
        vlive = sum(live.get(k, 0) for k in vshare) + 1
        best = None
        for j in running:
            if j["id"] in exclude or (archs and j["recipe"]["arch"] not in archs):
                continue
            if recipes.memory_mb(j["recipe"]) > ram_mb:
                continue
            jid = j["id"]
            need = j["recipe"]["train"]["updates_per_round"] - self.st(jid).count - live[jid]
            if j.get("kind") == "ops":
                tier, behind = (3 if ops_ok else -1), 0
            elif jid in fshare:
                tier, behind = 2, fshare[jid] * flive - live[jid]
            else:
                tier, behind = 1, vshare.get(jid, 0) * vlive - live[jid]
            score = (need > 0, tier, round(behind, 6), -need if need > 0 else 0, -live[jid])
            if best is None or score > best[0]:
                best = (score, j)
        return best[1] if best else None

    def active_votes(self, job):
        """Votes from keys that earned the right by working and helped recently."""
        if "voters" not in job:
            return job.get("votes", 0)
        cutoff = time.time() - recipes.VOTE_ACTIVE_DAYS * 86400
        n = 0
        for pub in job.get("voters", []):
            w = self.s.get("workers", pub) or {}
            if w.get("work_credits", 0) >= recipes.VOTE_AFTER_WORK and w.get("last_work", 0) >= cutoff:
                n += 1
        return n

    def vote_shares(self):
        """Share of the vote-shared computers for each running project without credits left."""
        return recipes.commons_shares({j["id"]: self.active_votes(j) for j in self.s.all("jobs")
                                       if j.get("status") == "running" and j.get("kind") != "ops"
                                       and recipes.credits_left(j) <= 0})

    def lease(self, job, pub):
        with self.lock:
            st = self.st(job["id"])
            ds = self.dataset(job)
            shards = ds["shards"]
            shard = shards[job["cursor"] % len(shards)]
            job["cursor"] += 1
            self.s.put("jobs", job["id"], job)
            tid = secrets.token_urlsafe(12)
            st.leases[tid] = {"id": tid, "job": job["id"], "pub": pub, "round": job["round"], "expires": time.time() + LEASE_S, "shard": shard["sha256"]}
            self.s.put("leases", tid, st.leases[tid])
            return {
                "task_id": tid, "job_id": job["id"], "title": job["title"], "round": job["round"],
                "recipe": job["recipe"], "data_kind": ds["kind"],
                "shard": {"sha256": shard["sha256"], "url": f"/api/blob/{shard['blob']}", "size": shard["size"]},
                "weights": {"sha256": job["weights_sha"], "url": f"/api/blob/{job['weights_blob']}"},
                "seed": secrets.randbits(31), "expires": int(time.time() + LEASE_S),
                "credits": recipes.task_credits(job["recipe"]),
            }

    def submit(self, tid, pub, raw: bytes, meta: dict):
        """Validate one update. Returns (accepted, reason, credits)."""
        with self.lock:
            job = next((j for j in self.s.all("jobs") if tid in self.st(j["id"]).leases), None)
            if not job:
                return False, "unknown or expired task", 0
            st = self.st(job["id"])
            lease = st.leases.pop(tid)
            self._drop_lease(tid)
            if lease["pub"] != pub:
                return False, "task belongs to another key", 0
            if lease["expires"] < time.time() - 60:
                return False, "lease expired", 0
            stale = lease["round"] != job["round"] or job["status"] != "running"
            try:
                delta = weights.load(raw)
            except Exception:
                return False, "update is not valid safetensors", 0
            base = self.base_model(job) if not stale else None
            if stale:
                return False, "round already closed (no penalty)", 0
            sd = weights.state(base)
            if set(delta) - set(sd) or any(delta[k].shape != sd[k].shape for k in delta):
                return False, "update does not match the model", 0
            if any(not torch.isfinite(v).all() for v in delta.values()):
                return False, "update contains NaN/inf", 0
            dn = math.sqrt(sum(float((v ** 2).sum()) for v in delta.values()))
            # Adam moves each weight by at most about lr per step, so real training at
            # these settings can't move the weights further than this.
            t = job["recipe"]["train"]
            cap = 1.5 * t["lr"] * t["local_steps"] * math.sqrt(sum(v.numel() for v in delta.values()))
            if dn > cap:
                return False, f"update larger than training at these settings can produce ({dn:.2f} > {cap:.2f})", 0
            if dn == 0:
                return False, "empty update", 0
            norms = job.get("norms", [])
            if len(norms) >= 3:
                med = sorted(norms)[len(norms) // 2]
                if dn < 0.3 * med:  # honest training at these settings moves weights a predictable amount
                    return False, f"update far smaller than real training produces ({dn:.3f} vs typical {med:.3f})", 0
            if st.val is None or st.val[0] != job["round"]:
                st.val = (job["round"], self.val_loss(base, job))
            trial = models.build(job["recipe"]["arch"], job["recipe"]["config"])
            trial.load_state_dict({k: sd[k] + delta.get(k, 0) for k in sd}, strict=False)
            trial.eval()
            v_new = self.val_loss(trial, job)
            v_base = st.val[1]
            if not v_new <= v_base * 1.03 + 0.12:  # slack: one fresh-Adam local run wobbles a nearly-converged model a little
                return False, f"the model got worse on test data it never trained on (error {v_base:.3f} → {v_new:.3f}; lower is better)", 0
            # accept
            job["norms"] = (norms + [round(dn, 5)])[-25:]
            if st.sum is None:
                st.sum = {k: v.clone() for k, v in delta.items()}
            else:
                for k, v in delta.items():
                    st.sum[k] += v
            st.count += 1
            pb = f"jobs/{job['id']}/partial.safetensors"
            self.b.put(pb, weights.dump(st.sum))
            job["partial"] = {"round": job["round"], "count": st.count, "blob": pb}
            credits = recipes.task_credits(job["recipe"])
            if not self.ledger(pub, credits, "work", job["id"], dedup=f"work:{tid}"):
                return False, "already credited", 0
            recipes.spend(job, credits)
            job["compute_flops"] = job.get("compute_flops", 0) + recipes.task_flops(job["recipe"])
            if self.on_work:
                self.on_work(job, credits, recipes.task_flops(job["recipe"]))
            job["accepted"] = job.get("accepted", 0) + 1
            job.setdefault("contributors", {})
            fp = pub[:16]
            job["contributors"][fp] = job["contributors"].get(fp, 0) + 1
            self.s.put("jobs", job["id"], job)
            self.maybe_close(job)
            how = "got better" if v_new < v_base else "held steady"
            return True, f"accepted: the model {how} on test data it never trained on (error {v_base:.3f} → {v_new:.3f}; lower is better)", credits

    def maybe_close(self, job, force=False):
        st = self.st(job["id"])
        need = job["recipe"]["train"]["updates_per_round"]
        timed_out = time.time() - st.started > ROUND_TIMEOUT_S
        if st.count >= need or (st.count > 0 and (timed_out or force)):
            self.merge(job)
        elif timed_out:
            st.started = time.time()

    KEEP_ROUNDS = 2  # the current round, plus the previous one that in-flight pieces were trained from

    def prune_rounds(self, job_id, latest):
        """Delete jobs/<id>/r<N>.safetensors older than the latest KEEP_ROUNDS rounds."""
        try:
            for name in self.b.list(f"jobs/{job_id}"):
                m = re.fullmatch(r"jobs/.+/r(\d+)\.safetensors", name)
                if m and int(m.group(1)) <= latest - self.KEEP_ROUNDS:
                    self.b.delete(name)
        except Exception as e:  # never let cleanup break a merge
            log.warning("pruning old rounds of %s failed: %s", job_id, e)

    @torch.no_grad()
    def merge(self, job):
        st = self.st(job["id"])
        t = job["recipe"]["train"]
        base = self.base_model(job)
        sd = {k: v.clone() for k, v in weights.state(base).items()}
        g = {k: -v / st.count for k, v in st.sum.items()}  # pseudo-gradient
        mom = weights.load(self.blob(job["momentum_blob"])) if job.get("momentum_blob") else {}
        mu, lr = t["outer_momentum"], t["outer_lr"]
        new_mom = {}
        for k, gk in g.items():
            m = mu * mom.get(k, torch.zeros_like(gk)) + gk
            new_mom[k] = m
            sd[k] -= lr * (gk + mu * m)
        r = job["round"] + 1
        model = models.build(job["recipe"]["arch"], job["recipe"]["config"])
        model.load_state_dict(sd, strict=False)
        model.eval()
        raw = weights.dump(model)
        name = f"jobs/{job['id']}/r{r}.safetensors"
        self.b.put(name, raw)
        self.b.put(f"jobs/{job['id']}/momentum.safetensors", weights.dump(new_mom))
        job.update(round=r, weights_blob=name, weights_sha=sha256(raw), momentum_blob=f"jobs/{job['id']}/momentum.safetensors")
        self.prune_rounds(job["id"], r)
        vl = self.val_loss(model, job)
        job["history"].append({"round": r, "val_loss": round(vl, 4), "updates": st.count, "t": int(time.time())})
        if job["recipe"]["arch"] == "tiny-gpt" and (r % 5 == 0 or r == t["rounds"]):
            torch.manual_seed(r)
            job["samples"] = (job.get("samples", []) + [{"round": r, "text": model.generate(b"Once upon a time", 160)}])[-6:]
        if r >= t["rounds"]:
            job["status"] = "done"
            job["finished"] = int(time.time())
            if self.on_done:  # unspent credits go back to whoever put them in
                self.on_done(job)
        job.pop("partial", None)
        self.s.put("jobs", job["id"], job)
        for tid in list(st.leases):
            self._drop_lease(tid)
        self.state[job["id"]] = JobState()

    def tick(self):
        with self.lock:
            for j in self.s.all("jobs"):
                if j.get("status") == "running":
                    st = self.st(j["id"])
                    now = time.time()
                    for k in [k for k, v in st.leases.items() if v["expires"] <= now - 120]:
                        st.leases.pop(k); self._drop_lease(k)
                    self.maybe_close(j)

    def online(self):
        now = time.time()
        return len({l["pub"] for st in self.state.values() for l in st.leases.values() if l["expires"] > now})
