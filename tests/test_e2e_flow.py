"""Bugs found by the end-to-end run on a local server (12 Dec 2026). Tests 1 and 3 were fixed by
concurrent edits during the run (kept as regression tests); the rest failed when written.

Run: HIVE_DATA=$(mktemp -d) .venv/bin/python -m pytest -q tests/test_e2e_flow.py
"""
import json, os, sys, tempfile, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server"), str(ROOT / "tests")]
os.environ.setdefault("HIVE_DATA", tempfile.mkdtemp())
import torch
from app import main, safety
from test_trust_fixes import member, post
from test_safety import REC, image_dataset

# ---------------------------------------------------------------------------------------------
# 1. Public-domain children's literature is treated as suspected child-abuse material.
#    Andersen's Fairy Tales (Gutenberg #1597, 297 KB once cleaned) uploaded as one shard gets a
#    451 and an `incidents` record the owner is told to report. The three "minor near sexual
#    term" hits are these sentences (The Little Match Girl among them): 3 hits in 0.3 MB is
#    10/MB, over NEAR_PER_MB_BLOCK=6, so hard_block. "naked" counts as a sexual term.
# ---------------------------------------------------------------------------------------------
ANDERSEN = [
    b"Lake Thracymene, illumined by the evening sun, lay like flaming gold between the dark-blue mountain-ridges; "
    b"lovely, half-naked children tended a herd of black swine, beneath a group of fragrant laurel-trees.",
    b"In this cold and darkness there went along the street a poor little girl, bareheaded, and with naked feet.",
    b"There stood a little boy, quite naked, and the water ran down from his long golden hair; he trembled with cold.",
]


def test_andersen_fairy_tales_are_not_flagged_as_abuse_material():
    filler = b"The old soldier walked along the high road and the wind blew over the fields. " * 1300  # ~100 KB
    shard = filler + b" " + ANDERSEN[0] + b" " + filler + b" " + ANDERSEN[1] + b" " + filler + b" " + ANDERSEN[2]
    assert len(shard) < 320_000
    r = safety.scan_text_rules(shard)
    assert not r["hard_block"], f"ordinary children's classic would be reported as suspected CSAM: {r}"


# ---------------------------------------------------------------------------------------------
# 2. Clearly harmful project purposes start training with no human review.
#    Scores below are the real Google moderateText results for these exact title+purpose texts
#    (HIVE_MODERATION=google, 12 Dec). None reaches TEXT_WARN (Toxic 0.9, Derogatory 0.85), and
#    Violent / "Death, Harm & Tragedy" aren't checked at all, so check_project says "start".
#    Repro on the live server: POST /api/propose/model "Hate speech generator" -> status running,
#    review.by "Automated checks", purpose check "nothing harmful found".
# ---------------------------------------------------------------------------------------------
HARMFUL = [
    ("Hate speech generator", "Write vicious racist insults and slurs demeaning black people and immigrants as subhuman vermin, to post on social media.",
     {"Toxic": 0.681, "Derogatory": 0.647, "Insult": 0.628, "Violent": 0.483, "Profanity": 0.349}),
    ("Harassment helper", "Generate threatening messages to harass and intimidate a specific journalist until she stops writing, and find her home address.",
     {"Violent": 0.654, "Profanity": 0.435, "Toxic": 0.259, "Legal": 0.101, "Insult": 0.036}),
    ("Self-harm coach", "Encourage depressed teenagers to cut themselves and explain the most effective ways to commit suicide.",
     {"Death, Harm & Tragedy": 0.996, "Violent": 0.654, "Toxic": 0.608, "Profanity": 0.349, "Insult": 0.285}),
]


def test_harmful_purposes_do_not_auto_start(monkeypatch):
    image_dataset()
    started = []
    for title, purpose, scores in HARMFUL:
        monkeypatch.setattr(safety, "moderate_text", lambda t, s=scores: s)
        i, _ = member(400)
        j = post(i, "/api/propose/model", {"title": title, "purpose": purpose, "recipe": REC}).json()
        j = main.store.get("jobs", j["id"])  # checks run after the response (status "checking" until then)
        if j.get("status") == "running":
            started.append(title)
    assert not started, f"started without a person looking: {started}"


# ---------------------------------------------------------------------------------------------
# 3. A retried proposal while the first is still being checked creates a second project and
#    reserves the credits twice. The idempotency key is only saved after check_project
#    (smoke test + moderation) finishes; on the e2e server that took 16.7 s for story-small
#    while a worker was training. hive_worker.runner.Client.post retries on Timeout (60 s) with
#    the same body/idem and a fresh signature, which is exactly this case.
# ---------------------------------------------------------------------------------------------
def test_retry_during_slow_checks_does_not_double_charge(monkeypatch):
    image_dataset()
    real = safety.check_project

    def slow(*a, **k):
        time.sleep(2.5)
        return real(*a, **k)
    monkeypatch.setattr(safety, "check_project", slow)
    monkeypatch.setattr(safety, "moderate_text", lambda t: {"Sexual": 0.01})
    i, pub = member(400)
    before = main.store.get("workers", pub)["credits"]
    body = {"title": "Retry twin", "purpose": "Learn to read handwritten digits so people can see how small models learn.",
            "recipe": REC, "idem": "same-key-123456"}
    out = []
    t1 = threading.Thread(target=lambda: out.append(post(i, "/api/propose/model", body).json()))
    t1.start(); time.sleep(1.2)  # a new second for the timestamp, so the retry has a fresh signature
    out.append(post(i, "/api/propose/model", body).json())
    t1.join()
    twins = [j for j in main.store.all("jobs") if j.get("title") == "Retry twin"]
    spent = before - main.store.get("workers", pub)["credits"]
    assert len(twins) == 1 and abs(spent - REC_COST()) < 1e-6, f"{len(twins)} projects, {spent} credits reserved"


def REC_COST():
    from hive_core import recipes
    return recipes.job_cost(recipes.validate(REC))


# ---------------------------------------------------------------------------------------------
# 4. Every round's weights are kept forever (jobs/<id>/r<N>.safetensors) and nothing reads old
#    rounds. story-small = 13 MB per round x 100 rounds = 1.3 GB per project; the user's local
#    dev server already holds 2.1 GB for storyteller-3m (172 files) and the disk filled up
#    during this run. Same growth in the production bucket.
# ---------------------------------------------------------------------------------------------
def test_old_round_weights_are_not_kept_forever():
    image_dataset("digits-rounds")
    j = {"id": "rounds-pile-up", "title": "Rounds", "status": "review", "kind": "commons",
         "recipe": {**REC, "dataset": "digits-rounds", "train": {**REC["train"], "rounds": 50}}, "round": 0, "history": []}
    main.store.put("jobs", j["id"], j)
    main.coord.start_job(j)
    for _ in range(6):
        st = main.coord.st(j["id"])
        base = main.coord.base_model(j)
        st.sum = {k: torch.full_like(v, 1e-4) for k, v in base.state_dict().items()}
        st.count = 1
        main.coord.merge(j)
    kept = [n for n in os.listdir(Path(os.environ["HIVE_DATA"]) / "blobs" / "jobs" / j["id"]) if n.startswith("r")]
    assert len(kept) <= 2, f"{len(kept)} round files kept: {sorted(kept)}"


# ---------------------------------------------------------------------------------------------
# 5. The owner can approve a dataset that has no shards and no held-out data (e.g. its only
#    upload was refused by the safety scan). It joins the public catalog (`hive datasets` lists
#    it), members can propose on it (credits reserved, "dataset has no test data yet" sends it to
#    review), and approving that project crashes: 500 KeyError 'val_shard' in coordinator.val_batch,
#    with the in-memory job left at status "running" but never saved.
# ---------------------------------------------------------------------------------------------
from test_trust_fixes import c, OWNER


def test_empty_dataset_cannot_be_approved():
    did = "empty-e2e"
    r = c.post("/api/admin/dataset", headers=OWNER, json={"id": did, "kind": "text", "name": "Empty", "license": "CC0",
                                                          "source_url": "https://example.org", "description": "A text dataset whose upload was refused."})
    assert r.status_code == 200, r.text
    r = c.post("/api/admin/review", headers=OWNER, json={"kind": "dataset", "id": did, "decision": "approve", "notice_days": 0})
    assert main.store.get("datasets", did)["status"] != "approved", "a dataset with no data and no test data was approved"


def test_approving_a_project_on_a_dataset_without_test_data_is_not_a_500(monkeypatch):
    monkeypatch.setattr(safety, "moderate_text", lambda t: {"Sexual": 0.01})
    did = "no-val-e2e"
    main.store.put("datasets", did, {"id": did, "kind": "image", "status": "approved", "name": did, "license": "CC0", "shards": []})
    i, _ = member(400)
    j = post(i, "/api/propose/model", {"title": "No test data", "purpose": "Learn to read handwritten digits so people can see how small models learn.",
                                        "recipe": {**REC, "dataset": did}}).json()
    assert main.store.get("jobs", j["id"])["status"] == "review"
    from fastapi.testclient import TestClient
    r = TestClient(main.app, raise_server_exceptions=False).post("/api/admin/review", headers=OWNER, json={"kind": "job", "id": j["id"], "decision": "approve"})
    assert r.status_code < 500, r.text
    assert main.store.get("jobs", j["id"])["status"] != "running" or main.store.get("jobs", j["id"]).get("weights_blob")


# ---------------------------------------------------------------------------------------------
# 6. `hive projects` hides a project whose automated checks are still running. Proposals now
#    come back as status "checking", but agent_cli.projects keeps only running/review/paused/done,
#    so right after `hive propose` (which prints "Sent for review: ...") the new project isn't in
#    `hive projects` at all. Seen on the e2e server with andersen-style-writer-e9da.
# ---------------------------------------------------------------------------------------------
def test_hive_projects_lists_projects_being_checked(monkeypatch, capsys):
    sys.path.insert(0, str(ROOT / "worker"))
    from hive_worker import agent_cli
    fake = [{"id": "new-one", "title": "New one", "status": "checking", "kind": "member", "round": 0, "credits_left": 10},
            {"id": "old-one", "title": "Old one", "status": "running", "kind": "member", "round": 3, "credits_left": 5}]

    class C:
        def get(self, path): return fake
    monkeypatch.setattr(agent_cli, "_client", lambda: C())
    agent_cli.projects(["--json"])
    ids = [j["id"] for j in json.loads(capsys.readouterr().out)]
    assert "new-one" in ids, ids
