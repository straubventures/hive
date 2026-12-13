"""Adversarial review of auto-start + shard scanning. Each test asserts the CORRECT behaviour,
so a failure here is a real bug in the current code."""
import os, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server"), str(ROOT / "tests")]
os.environ.setdefault("HIVE_DATA", tempfile.mkdtemp())
import pytest
from app import main, safety
from test_trust_fixes import c, OWNER, member, post
from test_safety import REC, image_dataset, CLEAN

PURPOSE = "Learn to read handwritten digits so people can see how small models learn."
REAL_CHECK = safety.check_project


def _jobs_of(pub):
    return [j for j in main.store.all("jobs") if j.get("proposer_pub") == pub]


def test_retry_while_checks_run_does_not_charge_twice(monkeypatch):
    """runner.post retries after its 60 s timeout with the SAME idem key. The smoke test can take
    longer than that, so the retry arrives while the first request is still inside check_project."""
    monkeypatch.setattr(safety, "moderate_text", CLEAN)
    image_dataset()
    i, pub = member(400)
    body = {"title": "Digit reader retry", "purpose": PURPOSE, "recipe": REC, "idem": "retry-key-123456"}
    state = {"nested": False}

    def slow_check(job, scr, d, blob):
        if not state["nested"]:
            state["nested"] = True
            post(i, "/api/propose/model", body)  # the client's retry, same idem key
        return REAL_CHECK(job, scr, d, blob)

    monkeypatch.setattr(safety, "check_project", slow_check)
    before = main.store.get("workers", pub)["credits"]
    post(i, "/api/propose/model", body)
    jobs = _jobs_of(pub)
    spent = before - main.store.get("workers", pub)["credits"]
    assert len(jobs) == 1, f"one retried proposal created {len(jobs)} jobs and charged {spent} credits"


def test_admin_reject_during_checks_is_not_overridden(monkeypatch):
    """The job is stored as status 'review' (visible in the admin queue) before the checks run.
    An admin rejecting it in that window refunds it; the automated path then starts it anyway."""
    monkeypatch.setattr(safety, "moderate_text", CLEAN)
    image_dataset()
    i, pub = member(400)
    before = main.store.get("workers", pub)["credits"]

    def check_with_admin(job, scr, d, blob):
        r = c.post("/api/admin/review", headers=OWNER, json={"kind": "job", "id": job["id"], "decision": "reject"})
        assert r.status_code == 200
        return REAL_CHECK(job, scr, d, blob)

    monkeypatch.setattr(safety, "check_project", check_with_admin)
    post(i, "/api/propose/model", {"title": "Digit reader raced", "purpose": PURPOSE, "recipe": REC})
    j = _jobs_of(pub)[0]
    refunded = abs(main.store.get("workers", pub)["credits"] - before) < 1e-6
    assert not (j["status"] == "running" and refunded), "rejected + fully refunded job is running (trains for free)"


def test_start_job_failure_does_not_strand_credits(monkeypatch):
    monkeypatch.setattr(safety, "moderate_text", CLEAN)
    image_dataset()
    i, pub = member(400)
    before = main.store.get("workers", pub)["credits"]

    def boom(job):
        raise RuntimeError("blob store down")

    monkeypatch.setattr(main.coord, "start_job", boom)
    post(i, "/api/propose/model", {"title": "Digit reader boom", "purpose": PURPOSE, "recipe": REC})
    j = _jobs_of(pub)[0]
    charged = before - main.store.get("workers", pub)["credits"]
    # credits are reserved, the client got a 500 (and will retry with no idem record -> a second charge),
    # and the job sits in 'review' with an in-memory review "approve" that was never persisted.
    assert not (charged > 0 and j["status"] == "review" and j.get("review", {}).get("decision") == "approve"), j["status"]


@pytest.mark.parametrize("sentence", [
    b"A 2019 inquiry into child sexual abuse in boarding schools reported its findings.",
    b"Campaigners against child sex trafficking met the minister.",
    b"Police warned parents about underage sex and the law on consent.",
])
def test_news_mention_of_abuse_is_not_a_csam_incident(sentence):
    filler = b"The weather was mild and the harvest was good that year in the valley. " * 14000
    assert not safety.scan_text_rules(filler + sentence)["hard_block"]


def test_ordinary_victorian_phrases_are_not_minor_sexual_hits():
    for s in [b"The children followed the sexton into the churchyard.", b"She graduated summa cum laude; the kids cheered.",
              b"Children of either sex were admitted to the school.", b"The child put on her kid gloves; the naked branches swayed."]:
        assert not safety.NEAR.findall(s), s


def test_moderation_warning_keeps_job_away_from_non_owner_admins():
    j = {"status": "review", "screen": {"blocked": [], "warnings": []},
         "checks": [{"name": "words", "ok": True}, {"name": "purpose", "ok": False, "detail": "Toxic"}]}
    assert not main.passed_screening("job", j)


def test_dense_abuse_terms_still_raise_an_incident(monkeypatch):
    """screen.screen_shard runs first; if it fails (>=2 'porn' words/MB) safety.scan_text_shard never
    runs, so the most blatant shards get a plain 400 and no incident."""
    monkeypatch.setattr(safety, "moderate_text", CLEAN)
    did = "dense-bad"
    c.post("/api/admin/dataset", headers=OWNER, json={"id": did, "kind": "text", "name": did, "license": "CC0",
                                                    "source_url": "https://example.org", "description": "A test text dataset for safety scanning."})
    raw = b"Some story text. " * 1500 + b" child porn " * 3
    r = c.post(f"/api/admin/dataset/{did}/shard", headers=OWNER, content=raw)
    assert r.status_code == 451, (r.status_code, r.text[:120])
