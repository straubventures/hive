"""Round-based local-SGD coordinator (DiLoCo-style).

Each round: workers fetch the current weights plus one data shard, train for
`local_steps`, and upload only the weight change. The server checks each change
against a held-out batch, pays credits for accepted work, keeps each accepted
update (as uploaded, int8 or float16), and when enough updates arrive merges them
with a Byzantine-robust average and an outer optimiser step (hive_core.merge) to
produce the next round's weights."""
import contextlib, hashlib, hmac, logging, math, os, re, secrets, threading, time
from concurrent.futures import ThreadPoolExecutor
import torch
from hive_core import models, recipes, weights, data, merge as merging, delta_codec
from hive_core.signing import sha256
from .store import Replaced

LEASE_S = 20 * 60
ROUND_TIMEOUT_S = 25 * 60
VAL_BATCH = 16
# Upload format: dense int8 = 52% of the float16 the app sent before (26% of float32) with no loss
# change in tools/sim_training.py --codec (1.849 vs 1.849 after 10 rounds). Top-10% + error feedback
# is 13% of float16 but trained clearly worse there (2.364), so it stays off; set e.g. 0.1 to try it.
UPLOAD_TOPK = None
HEAVY_CLIPS_LIMIT = 3   # heavily clipped updates (of a key's last 10 merged) before it counts as bad work
SECRET_VAL_BATCH = 32  # hidden examples drawn fresh each round; never sent to workers
# Pieces handed out per round beyond updates_per_round, for computers that drop out or run slow.
# Past this a round is full: computers go to another project, or wait briefly for the next round.
LEASE_OVERSHOOT = 0.25
# Answers for a piece the server really handed out that can no longer be used. Never the
# computer's fault: no credits, no bad mark, and the app quietly fetches a new piece.
SKIP_ROUND = "This round finished before your piece arrived. No penalty — grabbing a fresh piece."
SKIP_EXPIRED = "Your piece's time ran out before it arrived. No penalty — grabbing a fresh piece."
SKIP_PAUSED = "This project was paused before your piece arrived. No penalty — grabbing a piece from another project."
SKIPS = (SKIP_ROUND, SKIP_EXPIRED, SKIP_PAUSED)
# One answer for both loss checks (the public test batch and the hidden per-round sample): saying
# which one failed, or giving numbers, would let someone probe the hidden sample.
REJECT_WORSE = "the model didn't improve on test data it never trained on"

# ---------- piece sizing (DiLoCo-style) ----------
# Each piece is sized to the computer asking so it should finish in about PIECE_TARGET_S
# (TAB_TARGET_S for a browser tab: phones are tabs and get the shorter target), by scaling its
# local steps within recipes.step_bounds(). Speed is measured per key from accepted pieces
# (FLOP/s, so it carries over between projects of different sizes) and kept as an exponential
# average in the worker record ("speed": {"flops_s", "overhead_s", "n"}; nothing identifying).
# Only clients that say they honour the size ("sizing": 1 when asking for a task) get sized
# pieces; older apps keep getting the recipe's local_steps and the old 20-minute deadline.
PIECE_TARGET_S = 180
TAB_TARGET_S = 120
SPEED_EMA = 0.3          # weight of the newest measurement
DEADLINE_SLACK = 3.0     # deadline = max(expected x slack, expected + DEADLINE_PAD_S), at most LEASE_S
DEADLINE_PAD_S = 300
MIN_LEASE_S = 300
# First-piece guesses before anything is measured (deliberately low: a slow first piece is the
# costly mistake; one accepted piece replaces the guess). FLOP/s per offered core / with a GPU.
PRIOR_CORE_FLOPS = {"app": 1.5e10, "tab": 4e9}
PRIOR_GPU_FLOPS = {"app": 1.5e11, "tab": 1.5e10}
PRIOR_OVERHEAD_S = {"app": 10.0, "tab": 20.0}

# Accepted pieces per member and project live in sharded docs ("contrib/<job>--<nn>": {member
# prefix: count}), not in the job doc, which would pass Firestore's 1 MiB limit at ~20k members.
# The job keeps the distinct count and the top TOP_CONTRIBUTORS. 64 shards hold ~2M members.
CONTRIB_SHARDS = 64
TOP_CONTRIBUTORS = 20


def contrib_shard(jid: str, fp: str) -> str:
    return f"{jid}--{int(sha256(fp.encode())[:8], 16) % CONTRIB_SHARDS:02x}"


def contributor_count(job: dict) -> int:
    """Distinct members with accepted work on a project (the public `contributors` number)."""
    if "contributor_count" in job:
        return job["contributor_count"]
    return len(job.get("contributors") or {})
log = logging.getLogger("hive.coordinator")

# ---------- locking ----------
# There is no global coordinator lock. Each project has its own lock (`Coordinator.job_lock(id)`,
# re-entrant) guarding its JobState (leases, accepted updates, caches), its job doc and its merge.
# Lock order, outermost first; take them only in this order:
#   1. one job lock: never hold two job locks at once (no code path needs two projects at once);
#   2. `_workers_lock`: member docs changed for this coordinator (credits via `ledger`, clip marks,
#      the refund in `on_done`);
#   3. the Store's / Outbox's own internal locks (taken inside their calls, they call nothing back).
# `_meta_lock` is a leaf: it only guards creating a job lock and the blob pool, and nothing is
# taken while it is held.
# Choosing a project (`pick_job`) takes no lock at all: it reads each project's count and a copy of
# its leases (`list(d.values())` is a single C call under the GIL, so it never sees a dict changing
# size) and treats the result as a snapshot. `lease()` then re-checks the round cap and status
# under that project's lock, so a stale snapshot can never hand out a piece past `round_cap`; the
# caller just picks again. When every round is full, `pick_job` answers before computing shares
# (no member-doc reads), which is the common case under heavy load.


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
        self.updates = []      # this round's accepted updates: {"blob", "pub", "norm"} (raw upload kept as a blob)
        self.sval = None       # (round, secret batch, base loss on it)
        self.last_lease = 0.0  # when this job last handed out a piece (breaks ties in pick_job)
        self.checking = 0      # claimed pieces being checked right now: still hold their slot in the round


class Coordinator:
    def __init__(self, store, blobs, ledger):
        self.on_done = None  # called when a job finishes (main.py refunds unspent credits)
        self.on_work = None  # called for each accepted update (main.py keeps running totals)
        self.s, self.b, self.ledger = store, blobs, ledger
        self.state: dict[str, JobState] = {}
        self._job_locks: dict[str, threading.RLock] = {}
        self._meta_lock = threading.Lock()       # leaf: creating job locks and the blob pool
        self._workers_lock = threading.RLock()   # member docs (credits, clip marks); after a job lock
        # Secret for the hidden per-round validation sample. main.py derives it from the server key
        # so it survives restarts; the random fallback is only for tools that build a bare Coordinator.
        self.val_secret = secrets.token_bytes(32)
        # Secret that makes task ids self-checking (main.py derives it from the server key), so a
        # piece that was really handed out is recognised even after its lease record is gone.
        self.lease_secret = secrets.token_bytes(32)
        torch.set_num_threads(2)
        # Updates checked at the same time (each check is two small forward passes with 2 threads).
        self.check_slots = threading.BoundedSemaphore(max(1, min(4, (os.cpu_count() or 2) // 2)))
        self._io = None  # small pool for blob reads at merge time and cleanup afterwards

    # ---------- helpers ----------
    def job_lock(self, jid):
        """This project's lock (see "locking" at the top: never hold two at once)."""
        lk = self._job_locks.get(jid)
        if lk is None:
            with self._meta_lock:
                lk = self._job_locks.setdefault(jid, threading.RLock())
        return lk

    def st(self, jid):
        st = self.state.get(jid)
        if st is not None:
            return st
        with self.job_lock(jid):
            if jid in self.state:
                return self.state[jid]
            st = JobState()
            job = self.s.get("jobs", jid) or {}
            st.leases = {k: v for k, v in ((l["id"], l) for l in self.s.all("leases") if l.get("job") == jid)}
            p = job.get("partial")
            if p and p.get("round") == job.get("round") and p.get("blob"):
                raw = self.b.get(p["blob"])
                if raw:
                    st.sum, st.count = weights.load(raw), p["count"]  # saved by an older version: a plain sum
            if p and p.get("round") == job.get("round") and p.get("updates"):
                st.updates = [u for u in p["updates"] if self.b.get(u["blob"]) is not None]
                st.count = len(st.updates) + (p.get("legacy", 0) if st.sum is not None else 0)
            self.state[jid] = st  # published only once fully loaded
            return st

    def _drop_lease(self, tid):
        self.s.delete("leases", tid)

    def blob(self, name):
        return self.b.get(name)

    def _must_lead(self):
        """Raise (store.Replaced) unless this copy of the server is the one that writes. Checked
        (meta/leader read at most 2 s ago) before every merge, round file and ledger line, so a copy
        being replaced in a deploy never merges on a stale round or writes over r{N}."""
        check = getattr(self.s, "ensure_leader", None)
        if check:
            check()

    def _leading(self):
        """store.leading(): the writes inside happen whole, and only from the copy that leads."""
        lead = getattr(self.s, "leading", None)
        return lead() if lead else contextlib.nullcontext()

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

    # Hidden validation: the public check batch above is fixed and public, so an update could be
    # tuned to it. Each round the server also draws SECRET_VAL_BATCH examples from the held-out
    # shard with a seed only it knows. The commitment is public during the round; the seed is
    # published once the round has closed (/api/jobs/{id}/validation), so anyone can re-draw it.
    def val_seed(self, job_id, rnd) -> int:
        mac = hmac.new(self.val_secret, f"hive-val:{job_id}:{int(rnd)}".encode(), hashlib.sha256).digest()
        return int.from_bytes(mac[:8], "big") >> 1  # 63 bits, fits torch.manual_seed

    @staticmethod
    def val_commit(job_id, rnd, seed) -> str:
        return sha256(f"hive-val-seed:{job_id}:{int(rnd)}:{int(seed)}".encode())

    def secret_val_batch(self, job, rnd):
        ds = self.dataset(job)
        if not ds or not ds.get("val_shard"):
            raise ValueError("the dataset has no test data yet")
        shard = data.open_shard(ds["kind"], self.blob(ds["val_shard"]["blob"]), job["recipe"])
        return shard.batch(SECRET_VAL_BATCH, torch.Generator().manual_seed(self.val_seed(job["id"], rnd)), "cpu")

    @torch.no_grad()
    def secret_val(self, base, trial, job, rnd=None, st=None):
        """(base loss, trial loss) on round `rnd`'s hidden sample (default: the current round)."""
        rnd = job["round"] if rnd is None else rnd
        st = st or self.st(job["id"])
        sval = st.sval
        if sval is None or sval[0] != rnd:
            b = self.secret_val_batch(job, rnd)
            sval = st.sval = (rnd, b, float(base.loss(b)))
        return sval[2], float(trial.loss(sval[1]))

    # ---------- task ids ----------
    # A task id is "<random>-<round>-<mac>", the mac binding the random part, project, round and
    # key. Lease records are dropped when a round merges or a lease runs out; the mac still shows
    # that this server gave this piece to this key, so a late piece is a no-penalty skip, while a
    # made-up id still counts as a rejection.
    def _tid_mac(self, rnd_part, job_id, rnd, pub):
        msg = f"hive-lease:{rnd_part}:{job_id}:{int(rnd)}:{pub}".encode()
        return hmac.new(self.lease_secret, msg, hashlib.sha256).hexdigest()[:24]

    def new_tid(self, job_id, rnd, pub):
        r = secrets.token_hex(8)
        return f"{r}-{int(rnd)}-{self._tid_mac(r, job_id, rnd, pub)}"

    def issued(self, tid, pub):
        """(job, round) if this server issued task `tid` to `pub`, else None."""
        m = re.fullmatch(r"([0-9a-f]{16})-(\d{1,9})-([0-9a-f]{24})", str(tid))
        if not m:
            return None
        rnd = int(m.group(2))
        for j in self.s.all("jobs"):
            if hmac.compare_digest(self._tid_mac(m.group(1), j["id"], rnd, pub), m.group(3)):
                return j, rnd
        return None

    def round_cap(self, job):
        upr = job["recipe"]["train"]["updates_per_round"]
        return upr + max(1, math.ceil(upr * LEASE_OVERSHOOT))

    @staticmethod
    def live_leases(st, job, now):
        """Unexpired leases on the job's current round. Safe without the job lock (a copy)."""
        rnd = job["round"]
        return sum(1 for l in list(st.leases.values()) if l["round"] == rnd and l["expires"] > now)

    @staticmethod
    def done_or_checking(st):
        """Accepted pieces plus claimed ones still being checked (their lease is gone but they
        may yet be accepted, so they keep their slot under round_cap)."""
        return st.count + getattr(st, "checking", 0)

    # ---------- job lifecycle ----------
    def start_job(self, job):
        """Create round-0 weights for an approved job."""
        torch.manual_seed(int(sha256(job["id"].encode())[:8], 16))
        m = models.build(job["recipe"]["arch"], job["recipe"]["config"])
        raw = weights.dump(m)
        m.eval()
        vl = self.val_loss(m, job)  # first, so a dataset without test data fails before anything changes
        name = f"jobs/{job['id']}/r0.safetensors"
        with self._leading():
            self.b.put(name, raw)
            job.update(status="running", round=0, weights_blob=name, weights_sha=sha256(raw), started=int(time.time()),
                       momentum_blob=None, cursor=0, history=[], samples=[])
            job["history"].append({"round": 0, "val_loss": round(vl, 4), "updates": 0, "t": int(time.time())})
            self.s.put("jobs", job["id"], job)

    def pick_job(self, ram_mb, exclude=(), archs=None, info=None):
        """Every project is treated the same; there are no special ones. Order:
        1. network operations (verification, evaluation, screening), at most OPS_SHARE_CAP;
        2. funded projects (credits from whoever proposed it, or donated by anyone) train
           first, sharing computers by credits left, until those credits are spent;
        3. everything else shares the remaining computers by votes (recipes.commons_shares).
        Within a tier the project furthest below its share gets the next computer.
        Nobody, including the owner, gets priority for their own research.
        A project whose round already has enough pieces out (accepted + live leases at
        round_cap) is skipped; if that's why nothing was found, info["full"] is set."""
        now = time.time()
        running = [j for j in self.s.all("jobs") if j.get("status") == "running"]
        live = {j["id"]: self.live_leases(self.st(j["id"]), j, now) for j in running}
        counts = {j["id"]: self.done_or_checking(self.st(j["id"])) for j in running}
        if all(counts[j["id"]] + live[j["id"]] >= self.round_cap(j) for j in running):
            # Fast path, no locks and no member-doc reads: every round is full. Same answer the
            # loop below gives: nothing, with info["full"] if any project would otherwise fit.
            if info is not None and any(self._fits(j, ram_mb, exclude, archs) for j in running):
                info["full"] = True
            return None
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
            if not self._fits(j, ram_mb, exclude, archs):
                continue
            jid = j["id"]
            if counts[jid] + live[jid] >= self.round_cap(j):
                if info is not None:
                    info["full"] = True
                continue
            need = j["recipe"]["train"]["updates_per_round"] - counts[jid] - live[jid]
            if j.get("kind") == "ops":
                tier, behind = (3 if ops_ok else -1), 0
            elif jid in fshare:
                tier, behind = 2, fshare[jid] * flive - live[jid]
            else:
                tier, behind = 1, vshare.get(jid, 0) * vlive - live[jid]
            # Last: on an exact tie the project that waited longest goes first. Without it a lone
            # computer (pieces one after another, so no live leases to compare) always got the
            # first project in the list and equal-share projects never trained.
            score = (need > 0, tier, round(behind, 6), -need if need > 0 else 0, -live[jid],
                     -getattr(self.st(jid), "last_lease", 0.0))
            if best is None or score > best[0]:
                best = (score, j)
        return best[1] if best else None

    @staticmethod
    def _fits(j, ram_mb, exclude, archs):
        if j["id"] in exclude or (archs and j["recipe"]["arch"] not in archs):
            return False
        return recipes.memory_mb(j["recipe"]) <= ram_mb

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

    @staticmethod
    def prior_speed(offer):
        """(FLOP/s, overhead s) guessed from an offer, before anything is measured."""
        o = offer or {}
        kind = "tab" if o.get("client") == "tab" else "app"
        f = max(1, int(o.get("cores") or 1)) * PRIOR_CORE_FLOPS[kind] + (PRIOR_GPU_FLOPS[kind] if o.get("gpu") else 0)
        return f, PRIOR_OVERHEAD_S[kind]

    def size_piece(self, job, w, sized=True):
        """{"steps", "eta_s", "lease_s", "measured"} for a piece of `job` for worker record `w`.
        Unsized (an older app): the recipe's local_steps and the old LEASE_S deadline."""
        r = job["recipe"]
        offer = (w or {}).get("offer") or {}
        sp = (w or {}).get("speed") or {}
        measured = bool(sp.get("flops_s"))
        flops_s, over = (float(sp["flops_s"]), float(sp.get("overhead_s", 0))) if measured else self.prior_speed(offer)
        target = TAB_TARGET_S if offer.get("client") == "tab" else PIECE_TARGET_S
        over = max(0.0, min(over, target / 2))
        per_step = recipes.step_flops(r)
        if sized:
            lo, hi = recipes.step_bounds(r)
            steps = int(max(lo, min(hi, (target - over) * flops_s / per_step)))
        else:
            steps = int(r["train"]["local_steps"])
        eta = over + steps * per_step / flops_s
        lease_s = LEASE_S
        if sized and measured:
            lease_s = int(min(LEASE_S, max(MIN_LEASE_S, eta * DEADLINE_SLACK, eta + DEADLINE_PAD_S)))
        return {"steps": steps, "eta_s": int(math.ceil(eta)), "lease_s": lease_s, "measured": measured}

    @staticmethod
    def done_steps(lease, recipe, meta):
        """Steps to pay and weight a piece by: what the worker reports doing, never more than was
        leased (old apps run the recipe's local_steps, which is also what they were leased)."""
        leased = int(lease.get("steps") or recipe["train"]["local_steps"])
        try:
            rep = int((meta or {}).get("steps") or 0)
        except (TypeError, ValueError):
            rep = 0
        return max(1, min(rep, leased)) if rep > 0 else leased

    def note_speed(self, pub, recipe, steps, lease, meta, now=None):
        """Fold one accepted piece into the key's measured speed (caller holds _workers_lock)."""
        issued = lease.get("issued")
        if not issued:
            return
        wall = max(0.1, (now or time.time()) - issued)
        try:
            train = float((meta or {}).get("seconds") or 0)
        except (TypeError, ValueError):
            train = 0.0
        try:  # time the client held the piece paused (tab in the background, app paused while in use): not this device's speed
            paused = float((meta or {}).get("paused_s") or 0)
        except (TypeError, ValueError):
            paused = 0.0
        if paused == paused and 0 < paused:  # not NaN
            wall = max(0.1, wall - min(paused, max(0.0, wall - max(train, 0.0))))
        train = wall if not 0 < train <= wall else max(train, 0.05 * wall)
        w = self.s.get("workers", pub)
        if not w:
            return
        f, o = steps * recipes.step_flops(recipe) / train, min(wall - train, 600.0)
        sp = w.get("speed") or {}
        if sp.get("flops_s"):
            f = (1 - SPEED_EMA) * sp["flops_s"] + SPEED_EMA * f
            o = (1 - SPEED_EMA) * sp.get("overhead_s", o) + SPEED_EMA * o
        # 3 significant figures: enough to size pieces, too coarse to tell machines apart
        w["speed"] = {"flops_s": float(f"{f:.3g}"), "overhead_s": round(o, 1), "n": int(sp.get("n", 0)) + 1}
        self.s.put("workers", pub, w)

    def lease(self, job, pub, sized=False, w=None):
        """Hand out one piece of `job`, or None if it can't take one any more (its round filled
        up or it stopped since `pick_job` looked; the caller picks again). `sized`: the client
        honours the piece's "steps" (size_piece); `w`: the worker record (read if not given)."""
        self._must_lead()  # standby / replaced: its memory may be stale, so "round full" could be wrong (503, retry)
        with self.job_lock(job["id"]):
            st = self.st(job["id"])
            if job.get("status") != "running" or self.done_or_checking(st) + self.live_leases(st, job, time.time()) >= self.round_cap(job):
                return None
            st.last_lease = time.time()
            ds = self.dataset(job)
            shards = ds["shards"]
            shard = shards[job["cursor"] % len(shards)]
            job["cursor"] += 1
            self.s.put("jobs", job["id"], job)
            tid = self.new_tid(job["id"], job["round"], pub)
            size = self.size_piece(job, w if w is not None else self.s.get("workers", pub), sized)
            now = time.time()
            st.leases[tid] = {"id": tid, "job": job["id"], "pub": pub, "round": job["round"], "expires": now + size["lease_s"],
                              "shard": shard["sha256"], "steps": size["steps"], "issued": round(now, 2)}
            self.s.put("leases", tid, st.leases[tid])
            return {
                "task_id": tid, "job_id": job["id"], "title": job["title"], "round": job["round"],
                "recipe": job["recipe"], "data_kind": ds["kind"],
                "shard": {"sha256": shard["sha256"], "url": f"/api/blob/{shard['blob']}", "size": shard["size"]},
                "weights": {"sha256": job["weights_sha"], "url": f"/api/blob/{job['weights_blob']}"},
                "seed": secrets.randbits(31), "expires": int(now + size["lease_s"]),
                # Local steps for this piece (sized to this computer; older apps ignore it and run
                # recipe.train.local_steps, which is what they are leased), the expected seconds
                # from this key's measured speed, and the credits for the full piece.
                "steps": size["steps"], "eta_s": size["eta_s"], "speed_measured": size["measured"],
                "credits": recipes.task_credits(job["recipe"], size["steps"]),
                # Upload format the worker should use (hive_core.delta_codec). Old workers ignore
                # this and send float16; both are accepted.
                "upload": {"codec": delta_codec.CODEC, "topk": UPLOAD_TOPK, "error_feedback": True},
            }

    def submit(self, tid, pub, raw: bytes, meta: dict):
        """Validate one update. Returns (accepted, reason, credits).

        The project's lock is held only to claim the lease and, after validation, to record
        the result; decoding, the checks and the two held-out evaluations run outside it, so
        leases and other submissions don't queue behind them (tools/loadtest.py). If the round
        closes while an update is being checked, it gets the same "round already closed (no
        penalty)" answer as one that arrived after the merge.

        Only the copy that writes answers at all: a copy in standby (or replaced) has a stale view of
        leases and rounds and would tell members "round finished" for work the leader is waiting
        for, leaving its lease to block the round until it expires (store.Replaced: 503, retry)."""
        self._must_lead()
        with self.check_slots:  # also bounds how many decoded uploads are in memory at once
            verdict = self._claim_and_check(tid, pub, raw, meta)
        if not isinstance(verdict, dict):
            return verdict  # (False, reason, 0)
        job, st, rnd = verdict["job"], verdict["st"], verdict["round"]
        dn, v_base, v_new = verdict["checked"]
        released = False
        try:
            # Each update is kept on its own (as uploaded, so compact) for the robust merge.
            ub = f"jobs/{job['id']}/upd/r{rnd}-{tid}.safetensors"
            with self._leading():  # a copy being replaced neither stores nor credits it (the client retries)
                self.b.put(ub, raw)
                with self.job_lock(job["id"]):
                    st.checking -= 1; released = True
                    closed = job["round"] != rnd or job["status"] != "running" or self.state.get(job["id"]) is not st
                    if not closed:
                        return self._accept(job, st, tid, pub, ub, dn, v_base, v_new,
                                            steps=verdict["steps"], lease=verdict["lease"], meta=meta)
        finally:
            if not released:
                self._release_check(job, st)
        self._delete_blobs([ub])  # the round closed while this update was being checked
        return False, SKIP_PAUSED if job["status"] == "paused" and job["round"] == rnd else SKIP_ROUND, 0

    def _claim_and_check(self, tid, pub, raw, meta=None):
        """Claim the lease (locked), then run the checks (unlocked). Returns (False, reason, 0)
        or, for an update that passed, {"job", "st", "round", "checked": (norm, base loss, new loss)}."""
        job = next((j for j in self.s.all("jobs") if tid in self.st(j["id"]).leases), None)  # unlocked look
        if job is None:
            got = self.issued(tid, pub)
            if not got:  # never decode an upload for a task we didn't hand out (memory DoS)
                return False, "unknown or expired task", 0
        delta, bad = self._decode(raw, job or got[0])
        if job:
            with self.job_lock(job["id"]):
                got = self._claim(job, tid, pub, bad)
            if isinstance(got, dict):
                st, rnd = got["st"], got["round"]
                steps = self.done_steps(got["lease"], job["recipe"], meta)
                try:
                    v = self._check(job, st, rnd, got["base"], delta, got["norms"], steps=steps)  # unlocked
                except BaseException:
                    self._release_check(job, st)
                    raise
                if isinstance(v, str):
                    self._release_check(job, st)
                    return False, v, 0
                return {"job": job, "st": st, "round": rnd, "checked": v, "steps": steps, "lease": got["lease"]}  # submit() releases the slot
            if got is not None:
                return got
        # No lease record (or a concurrent submit of the same id claimed it first): the round
        # merged (which drops its leases), the lease ran out and was cleaned up, or the id was
        # never ours. Only the last counts against a key.
        got = got if job is None else self.issued(tid, pub)
        if not got:
            return False, "unknown or expired task", 0
        j, rnd = got
        if bad:
            return False, bad, 0
        if j.get("status") == "paused" and j.get("round") == rnd:
            return False, SKIP_PAUSED, 0
        return False, (SKIP_ROUND if j.get("round") != rnd or j.get("status") != "running" else SKIP_EXPIRED), 0

    @staticmethod
    def _decode(raw, job):
        """(delta, None) or (None, reason). Never decodes more values than the project's model
        could hold, so a small crafted upload can't make the server allocate gigabytes."""
        cap = 2 * recipes.param_count(job["recipe"]) + 100_000
        try:
            return delta_codec.decode(raw, max_elems=cap), None  # old float16/float32 uploads and the compact q8 format
        except Exception:
            return None, "update is not valid safetensors"

    def _claim(self, job, tid, pub, bad):
        """Caller holds the job lock. Claims lease `tid`: None if it is no longer there,
        (False, reason, 0), or {"st", "round", "base", "norms", "lease"} for the checks.
        "norms" are recent accepted sizes per sqrt(step) (sized pieces differ in steps)."""
        st = self.st(job["id"])
        if tid not in st.leases:
            return None
        if st.leases[tid]["pub"] != pub:
            return False, "task belongs to another key", 0  # left in place for its real owner
        lease = st.leases.pop(tid)
        self._drop_lease(tid)
        if bad:
            return False, bad, 0
        if lease["round"] != job["round"] or job["status"] not in ("running", "paused"):
            return False, SKIP_ROUND, 0
        if job["status"] == "paused":
            return False, SKIP_PAUSED, 0
        if lease["expires"] < time.time() - 60:
            return False, SKIP_EXPIRED, 0
        got = {"st": st, "round": job["round"], "base": self.base_model(job), "norms": list(job.get("unit_norms", [])),
               "lease": lease}
        st.checking += 1  # the piece keeps its slot until it is recorded or refused (submit() releases it)
        return got

    def _release_check(self, job, st):
        with self.job_lock(job["id"]):
            st.checking -= 1

    def _accept(self, job, st, tid, pub, ub, dn, v_base, v_new, steps=None, lease=None, meta=None):
        """Record an accepted update (caller holds the job lock and is inside _leading()).
        `steps`: local steps the piece is paid and weighted by (done_steps)."""
        self._must_lead()  # before anything changes: a replaced copy must not credit or count it
        steps = recipes.piece_steps(job["recipe"], steps)
        job.pop("norms", None)  # raw sizes from before sized pieces; unit_norms replaces them
        job["unit_norms"] = (job.get("unit_norms", []) + [round(dn / math.sqrt(steps), 6)])[-25:]
        st.updates.append({"blob": ub, "pub": pub, "norm": round(dn, 6), "steps": steps})
        st.count += 1
        job["partial"] = {"round": job["round"], "count": st.count, "updates": list(st.updates),
                          **({"blob": job["partial"]["blob"], "legacy": job["partial"].get("legacy", job["partial"]["count"])}
                             if st.sum is not None and (job.get("partial") or {}).get("blob") else {})}
        credits = recipes.task_credits(job["recipe"], steps)
        with self._workers_lock:
            paid = self.ledger(pub, credits, "work", job["id"], dedup=f"work:{tid}")
            if paid and lease:
                self.note_speed(pub, job["recipe"], steps, lease, meta)
        if not paid:
            return False, "already credited", 0
        recipes.spend(job, credits)
        flops = recipes.task_flops(job["recipe"], steps)
        job["compute_flops"] = job.get("compute_flops", 0) + flops
        if self.on_work:
            self.on_work(job, credits, flops)
        job["accepted"] = job.get("accepted", 0) + 1
        self.count_contribution(job, pub[:16])
        self.s.put("jobs", job["id"], job)
        try:
            self.maybe_close(job)
        except Replaced:  # replaced mid-way: the piece is recorded; the new copy merges the round
            pass
        how = "got better" if v_new < v_base else "held steady"
        return True, f"accepted: the model {how} on test data it never trained on (error {v_base:.3f} → {v_new:.3f}; lower is better)", credits

    def count_contribution(self, job, fp):
        """One more accepted piece from member prefix `fp` (caller holds the job lock)."""
        if "contributors" in job:  # a job doc from before the move
            self._migrate_job(job)
        sid = contrib_shard(job["id"], fp)
        had = (self.s.get("contrib", sid) or {}).get(fp, 0)
        self.s.incr("contrib", sid, {fp: 1})
        if not had:
            job["contributor_count"] = contributor_count(job) + 1
        top = [t for t in job.get("top_contributors", []) if t[0] != fp] + [[fp, had + 1]]
        top.sort(key=lambda t: (-t[1], t[0]))  # counts only grow, so this stays the exact top N
        job["top_contributors"] = top[:TOP_CONTRIBUTORS]

    def _migrate_job(self, job):
        """Move job['contributors'] into the shards. Idempotent: a shard keeps the larger count, and
        the job's count and top list are recomputed from every shard."""
        old = job.pop("contributors", None) or {}
        parts: dict = {}
        for fp, n in old.items():
            parts.setdefault(contrib_shard(job["id"], fp), {})[fp] = n
        for sid, part in parts.items():
            doc = dict(self.s.get("contrib", sid) or {})
            for fp, n in part.items():
                doc[fp] = max(doc.get(fp, 0), n)
            self.s.put("contrib", sid, doc)
        everyone = {}
        for i in range(CONTRIB_SHARDS):
            everyone.update(self.s.get("contrib", f"{job['id']}--{i:02x}") or {})
        job["contributor_count"] = len(everyone)
        job["top_contributors"] = [[fp, n] for fp, n in sorted(everyone.items(), key=lambda t: (-t[1], t[0]))[:TOP_CONTRIBUTORS]]

    def migrate_contributors(self) -> int:
        """At startup: move every job's contributors into the shards. Returns jobs moved."""
        moved = 0
        for job in list(self.s.all("jobs")):
            if "contributors" in job:
                with self.job_lock(job["id"]):
                    self._migrate_job(job)
                    self.s.put("jobs", job["id"], job)
                moved += 1
        return moved

    @torch.no_grad()
    def _check(self, job, st, rnd, base, delta, norms, steps=None):
        """The checks on one update against round `rnd`: a reason string if rejected, else
        (norm, base loss, new loss). Reads only the round's cached state, so it runs unlocked.
        `steps`: local steps of this piece; `norms`: recent sizes per sqrt(step)."""
        sd = weights.state(base)
        if set(delta) - set(sd) or any(delta[k].shape != sd[k].shape for k in delta):
            return "update does not match the model"
        if any(not torch.isfinite(v).all() for v in delta.values()):
            return "update contains NaN/inf"
        dn = math.sqrt(sum(float((v ** 2).sum()) for v in delta.values()))
        # Adam moves each weight by at most about lr per step, so real training at
        # these settings can't move the weights further than this.
        t = job["recipe"]["train"]
        steps = recipes.piece_steps(job["recipe"], steps)
        cap = 1.5 * t["lr"] * steps * math.sqrt(sum(v.numel() for v in delta.values()))
        if dn > cap:
            return f"update larger than training at these settings can produce ({dn:.2f} > {cap:.2f})"
        if dn == 0:
            return "empty update"
        if len(norms) >= 3:
            med = sorted(norms)[len(norms) // 2] * math.sqrt(steps)  # typical size for this many steps
            if dn < 0.3 * med:  # honest training at these settings moves weights a predictable amount
                return f"update far smaller than real training produces ({dn:.3f} vs typical {med:.3f})"
        val = st.val
        if val is None or val[0] != rnd:
            val = st.val = (rnd, self.val_loss(base, job))
        trial = models.build(job["recipe"]["arch"], job["recipe"]["config"])
        trial.load_state_dict({k: sd[k] + delta.get(k, 0) for k in sd}, strict=False)
        trial.eval()
        v_new = self.val_loss(trial, job)
        v_base = val[1]
        if not v_new <= v_base * 1.03 + 0.12:  # slack: one fresh-Adam local run wobbles a nearly-converged model a little
            return REJECT_WORSE
        s_base, s_new = self.secret_val(base, trial, job, rnd, st)
        if not s_new <= s_base * 1.03 + 0.12:  # same slack rule
            return REJECT_WORSE  # same words as the public check, so nobody can tell which one failed
        return dn, v_base, v_new

    def _pool(self):
        """Blob reads/deletes at merge time go out in parallel (one GCS round trip, not one per update)."""
        if self._io is None:
            with self._meta_lock:
                if self._io is None:
                    self._io = ThreadPoolExecutor(max_workers=8, thread_name_prefix="hive-blobs")
        return self._io

    def _delete_blobs(self, names):
        def rm(n):
            try:
                self.b.delete(n)
            except Exception:
                pass
        list(self._pool().map(rm, names))

    def maybe_close(self, job, force=False):
        with self.job_lock(job["id"]):
            self._maybe_close(job, force)

    def _maybe_close(self, job, force):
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
            old = []
            for name in self.b.list(f"jobs/{job_id}"):
                m = re.fullmatch(r"jobs/.+/r(\d+)\.safetensors", name)
                if m and int(m.group(1)) <= latest - self.KEEP_ROUNDS:
                    old.append(name)
            list(self._pool().map(self.b.delete, old))
        except Exception as e:  # never let cleanup break a merge
            log.warning("pruning old rounds of %s failed: %s", job_id, e)

    def merge(self, job):
        # a merge (round file, momentum, job doc) happens whole, and only on the copy that leads
        with self._leading(), self.job_lock(job["id"]):  # only this project waits; others keep leasing and recording
            self._merge(job)

    @torch.no_grad()
    def _merge(self, job):
        self._must_lead()
        st = self.st(job["id"])
        t = job["recipe"]["train"]
        base = self.base_model(job)
        sd = {k: v.clone() for k, v in weights.state(base).items()}
        ups = []
        for u, raw in zip(st.updates, self._pool().map(lambda u: self.b.get(u["blob"]), st.updates)):
            if raw is not None:
                ups.append({"delta": delta_codec.decode(raw), "pub": u["pub"],
                            "steps": u.get("steps") or t["local_steps"]})  # weighted by steps (merge.aggregate)
        legacy = st.count - len(st.updates)
        if st.sum is not None and legacy > 0:  # a plain running sum (older server version, or set directly)
            ups.append({"delta": st.sum, "pub": None, "weight": legacy})
        avg, info = merging.aggregate(ups)
        mom = weights.load(self.blob(job["momentum_blob"])) if job.get("momentum_blob") else {}

        def score(cand):
            m = models.build(job["recipe"]["arch"], job["recipe"]["config"])
            m.load_state_dict(cand, strict=False)
            m.eval()
            return self.val_loss(m, job)
        sd, new_mom, how = merging.outer_step(sd, avg, mom, {"mode": t.get("outer_mode", "adaptive"), "lr": t["outer_lr"],
                                                             "momentum": t["outer_momentum"]}, score=score)
        with self._workers_lock:
            self.note_clipping(ups, info)
        r = job["round"] + 1
        model = models.build(job["recipe"]["arch"], job["recipe"]["config"])
        model.load_state_dict(sd, strict=False)
        model.eval()
        raw = weights.dump(model)
        name = f"jobs/{job['id']}/r{r}.safetensors"
        self._must_lead()  # again right before r{N}: the merge itself takes a while
        self.b.put(name, raw)
        self.b.put(f"jobs/{job['id']}/momentum.safetensors", weights.dump(new_mom))
        job.update(round=r, weights_blob=name, weights_sha=sha256(raw), momentum_blob=f"jobs/{job['id']}/momentum.safetensors")
        self.prune_rounds(job["id"], r)
        vl = self.val_loss(model, job)
        job["history"].append({"round": r, "val_loss": round(vl, 4), "updates": st.count, "t": int(time.time()),
                               "merge": info["method"], "outer": how["chose"]})
        if job["recipe"]["arch"] == "tiny-gpt" and (r % 5 == 0 or r == t["rounds"]):
            torch.manual_seed(r)
            job["samples"] = (job.get("samples", []) + [{"round": r, "text": model.generate(b"Once upon a time", 160)}])[-6:]
        if r >= t["rounds"]:
            job["status"] = "done"
            job["finished"] = int(time.time())
            if self.on_done:  # unspent credits go back to whoever put them in
                with self._workers_lock:
                    self.on_done(job)
        job.pop("partial", None)
        self._delete_blobs([u["blob"] for u in st.updates])
        self.s.put("jobs", job["id"], job)
        for tid in list(st.leases):
            self._drop_lease(tid)
        self.state[job["id"]] = JobState()

    def note_clipping(self, ups, info):
        """Updates the robust merge had to shrink to less than HEAVY_CLIP of their size count
        against their key: after HEAVY_CLIPS_LIMIT of the last 10 merged updates, one bad mark
        goes into the same recent-work record that already pauses assignments for mostly-bad
        work (main.py). Credits are not touched."""
        for u, scale in zip(ups, info["clip"]):
            if not u.get("pub"):
                continue
            w = self.s.get("workers", u["pub"])
            if not w:
                continue
            w["clips"] = (w.get("clips", []) + [1 if scale < merging.HEAVY_CLIP else 0])[-10:]
            if sum(w["clips"]) >= HEAVY_CLIPS_LIMIT:
                w["recent"] = (w.get("recent", []) + [0])[-20:]
                w["heavy_clips"] = w.get("heavy_clips", 0) + 1
                w["clips"] = []
            self.s.put("workers", u["pub"], w)

    def tick(self):
        for j in self.s.all("jobs"):
            if j.get("status") == "running":
                with self.job_lock(j["id"]):  # one project at a time
                    st = self.st(j["id"])
                    now = time.time()
                    for k in [k for k, v in st.leases.items() if v["expires"] <= now - 120]:
                        st.leases.pop(k); self._drop_lease(k)
                    self._maybe_close(j, False)

    def online(self):
        now = time.time()
        return len({l["pub"] for st in list(self.state.values()) for l in list(st.leases.values()) if l["expires"] > now})
