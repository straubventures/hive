"""Referral bonus + admin limits, against an in-memory dev store."""
import json, os, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server")]
os.environ.setdefault("HIVE_DATA", tempfile.mkdtemp())
os.environ["OTEL_SDK_DISABLED"] = "true"
from fastapi.testclient import TestClient
from hive_core import signing
from app import main

c = TestClient(main.app)
OWNER = {"Authorization": "Bearer dev-admin"}


def post(ident, path, body):
    raw = json.dumps(body).encode(); ts = int(time.time())
    h = {"x-hive-key": ident.bundle, "x-hive-ts": str(ts), "content-type": "application/json",
         "x-hive-sig": ident.sign(signing.auth_message("POST", path, ts, raw))}
    return c.post(path, content=raw, headers=h)


def test_referral():
    a, b = signing.Identity.generate(), signing.Identity.generate()
    ra = post(a, "/api/worker/hello", {}).json()
    pa, pb = signing.key_id(a.bundle), signing.key_id(b.bundle)
    rb = post(b, "/api/worker/hello", {"ref": ra["ref_code"]}).json()
    assert rb["invited_progress"] == 0
    for i in range(70):  # simulate accepted work for b (and one piece for a)
        main.ledger(pb, 1.0, "work", "j", dedup=f"work:t{i}-{pb}")
    main.ledger(pa, 1.0, "work", "j", dedup=f"work:x-{pa}")
    wa, wb = main.store.get("workers", pa), main.store.get("workers", pb)
    assert wb["credits"] == 70 + 50 + 100 and wb["bonus_locked"] == 150 and "ref_by" not in wb
    assert wa["credits"] == 1 + 50 + 100 and wa["referrals"] == 1
    # paying twice does nothing; a late ref on an existing member is ignored
    c2 = signing.Identity.generate(); post(c2, "/api/worker/hello", {})
    r = post(c2, "/api/worker/hello", {"ref": ra["ref_code"]}).json()
    assert r["invited_progress"] is None
    # self-referral ignored
    d = signing.Identity.generate()
    from app.main import ref_code
    assert post(d, "/api/worker/hello", {"ref": ref_code(signing.key_id(d.bundle))}).json()["invited_progress"] is None


R = {"arch": "small-cnn", "config": {"channels": 1, "size": 28, "classes": 10, "width": 32}, "dataset": "mnist",
     "train": {"lr": 0.001, "batch_size": 64, "local_steps": 60, "rounds": 40, "updates_per_round": 3, "outer_lr": 0.7, "outer_momentum": 0.9}}


def test_admin_limits():
    x = c.post("/api/admin/admins", json={"name": "Xan"}, headers=OWNER).json()
    y = c.post("/api/admin/admins", json={"name": "Yu"}, headers=OWNER).json()
    z = c.post("/api/admin/admins", json={"name": "Zed"}, headers=OWNER).json()
    X = {"Authorization": "Bearer " + x["token"]}
    assert c.post("/api/admin/site", json={"support_url": "https://x"}, headers=X).status_code == 401
    assert c.post("/api/admin/job", json={}, headers=X).status_code == 401
    assert c.post("/api/admin/dataset", json={}, headers=X).status_code == 401
    main.store.put("jobs", "ok-job", {"id": "ok-job", "status": "review", "screen": {"blocked": [], "warnings": []}, "recipe": R})
    main.store.put("jobs", "warn-job", {"id": "warn-job", "status": "review", "screen": {"blocked": [], "warnings": ["w"]}, "recipe": R})
    q = c.get("/api/admin/queue", headers=X).json()
    ids = [j["id"] for j in q["jobs"]]
    assert "ok-job" in ids and "warn-job" not in ids and q["flags"] == []
    assert c.post("/api/admin/review", json={"kind": "job", "id": "warn-job", "decision": "reject"}, headers=X).status_code == 403
    assert c.post("/api/admin/review", json={"kind": "job", "id": "ok-job", "decision": "pause"}, headers=X).status_code == 403
    assert c.post("/api/admin/review", json={"kind": "job", "id": "ok-job", "decision": "reject"}, headers=X).status_code == 200
    # majority removal: removing Zed needs 3 of {owner, Xan, Yu}... majority of 3 = 2
    assert c.post(f"/api/admin/admins/{z['id']}/vote-remove", json={}, headers=X).json()["removed"] is False
    assert c.post(f"/api/admin/admins/{x['id']}/vote-remove", json={}, headers=X).status_code == 400
    Y = {"Authorization": "Bearer " + y["token"]}
    assert c.post(f"/api/admin/admins/{z['id']}/vote-remove", json={}, headers=Y).json()["removed"] is True
    assert c.get("/api/admin/me", headers={"Authorization": "Bearer " + z["token"]}).status_code == 401


def test_lease_survives_restart():
    jobs = [j for j in main.store.all("jobs") if j.get("status") == "running"
            and (main.store.get("datasets", j["recipe"]["dataset"]) or {}).get("shards")]  # fixtures may have test data only
    if not jobs:  # fresh temp store: make one tiny running job
        import pytest; pytest.skip("no running job in this store")
    j = jobs[0]
    t = main.coord.lease(j, "somepub")
    main.coord.state.clear()  # what a restart loses
    assert t["task_id"] in main.coord.st(j["id"]).leases


def test_votes_cost_real_work():
    R = {"arch": "small-cnn", "dataset": "mnist", "config": {"channels": 1, "size": 28, "classes": 10, "width": 8},
         "train": {"updates_per_round": 4, "batch_size": 8, "local_steps": 1, "lr": 0.001}}
    main.store.put("jobs", "vote-job", {"id": "vote-job", "kind": "commons", "status": "running", "round": 0, "recipe": R,
                                        "title": "t", "created": 0})
    fresh = signing.Identity.generate(); post(fresh, "/api/worker/hello", {})
    pf = signing.key_id(fresh.bundle)
    main.ledger(pf, 1.0, "work", "j", dedup=f"work:v1-{pf}")
    r = post(fresh, "/api/vote", {"job": "vote-job"})
    assert r.status_code == 403 and "500" in r.json()["detail"]  # one piece of work isn't enough
    for i in range(500):
        main.ledger(pf, 1.0, "work", "j", dedup=f"work:v{i + 2}-{pf}")
    r = post(fresh, "/api/vote", {"job": "vote-job", "k": 2})
    assert r.status_code == 200 and r.json() == {"votes": 1, "voted": True}
    w = main.store.get("workers", pf); w["last_work"] = int(time.time()) - 31 * 86400; main.store.put("workers", pf, w)
    assert main.coord.active_votes(main.store.get("jobs", "vote-job")) == 0  # inactive keys stop counting


def test_admin_two_step_sign_in(monkeypatch):
    from app import mfa
    monkeypatch.setattr(main, "MFA_REQUIRED", True)
    assert c.get("/api/admin/me", headers=OWNER).status_code == 401  # bare token no longer enough
    assert c.post("/api/admin/login", json={"token": "wrong"}).status_code == 401
    r = c.post("/api/admin/login", json={"token": "dev-admin"}).json()
    assert r["enroll"] and "<svg" in r["qr_svg"]
    secret = r["secret"]
    assert c.post("/api/admin/login", json={"token": "dev-admin", "code": "000000"}).status_code == 401
    now = int(time.time() // 30)
    good = mfa.code_at(secret, now)
    r = c.post("/api/admin/login", json={"token": "dev-admin", "code": good}).json()
    sess = {"Authorization": "Bearer " + r["session"]}
    assert c.get("/api/admin/me", headers=sess).json()["owner"] is True
    # the same code can't be used twice
    assert c.post("/api/admin/login", json={"token": "dev-admin", "code": good}).status_code == 401
    assert c.post("/api/admin/login", json={"token": "dev-admin"}).json() == {"need_code": True}
    c.post("/api/admin/logout", headers=sess)
    assert c.get("/api/admin/me", headers=sess).status_code == 401
    # five wrong codes lock sign-in for a while
    for _ in range(5):
        c.post("/api/admin/login", json={"token": "dev-admin", "code": "123456"})
    assert c.post("/api/admin/login", json={"token": "dev-admin", "code": mfa.code_at(secret, now + 1)}).status_code == 429
    main.store.delete("meta", "mfa-owner")


def test_agent_guides():
    r = c.get("/llms.txt")
    assert r.status_code == 200 and "install.sh | sh -s -- --share" in r.text and "__SERVER__" not in r.text
    s = c.get("/skill/SKILL.md").text
    assert s.startswith("---\nname: hive\n") and "__SERVER__" not in s
    assert "--service" in c.get("/install.sh").text


def test_plugin_skill_matches_served_skill():
    root = Path(__file__).resolve().parents[1]
    served = (root / "server/app/agents/SKILL.md").read_text().replace("__SERVER__", "https://thehivenet.web.app")
    assert (root / "plugins/hive/skills/hive/SKILL.md").read_text() == served
