"""Owner text alerts + the /approve pages they link to (Twilio's HTTP API is faked)."""
import os, re, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server"), str(ROOT / "tests")]
os.environ.setdefault("HIVE_DATA", tempfile.mkdtemp())
import httpx
import pytest
from app import main, safety, notify, mfa
from test_trust_fixes import c, OWNER, member, post
from test_safety import REC, image_dataset, CLEAN

PURPOSE = "Learn to read handwritten digits so people can see how small models learn."


class FakeResp:
    status_code = 201
    def raise_for_status(self): pass


@pytest.fixture
def texts(monkeypatch):
    for k, v in {"TWILIO_ACCOUNT_SID": "ACtest", "TWILIO_AUTH_TOKEN": "tok", "TWILIO_FROM": "+15550001111", "HIVE_OWNER_PHONE": "+15552223333"}.items():
        monkeypatch.setenv(k, v)
    sent = []
    monkeypatch.setattr(httpx, "post", lambda url, auth=None, data=None, timeout=None: sent.append((url, auth, data)) or FakeResp())
    main.store.put("meta", "notify-rate", {"id": "notify-rate", "sent": [], "summary_at": 0})
    before_mfa, before_jobs = main.store.get("meta", "mfa-owner"), {j["id"] for j in main.store.all("jobs")}
    yield sent
    # leave the shared store as other test files expect it (no owner enrolment, no extra running jobs)
    main.store.put("meta", "mfa-owner", before_mfa) if before_mfa else main.store.delete("meta", "mfa-owner")
    for j in main.store.all("jobs"):
        if j["id"] not in before_jobs:
            main.store.delete("jobs", j["id"])


def wait_for(sent, n, t=5.0):
    end = time.time() + t
    while len(sent) < n and time.time() < end:
        time.sleep(0.02)
    time.sleep(0.05)
    return [d["Body"] for _, _, d in sent]


def review_job(monkeypatch, title="Digit reader alert"):
    def down(text): raise safety.Unavailable("moderation unavailable")
    monkeypatch.setattr(safety, "moderate_text", down)
    image_dataset()
    i, pub = member(400)
    r = post(i, "/api/propose/model", {"title": title, "purpose": PURPOSE, "recipe": REC}).json()
    j = main.store.get("jobs", r["id"])
    assert j["status"] == "review"
    return j, pub


def owner_mfa():
    s = mfa.new_secret()
    main.store.put("meta", "mfa-owner", {"id": "mfa-owner", "secret": s, "last": 0, "fails": 0, "locked": 0})
    return s


def link_of(body):
    m = re.search(r"https?://\S+/approve/(\w+)/(\S+)\?t=(\S+)", body)
    return m.group(1), m.group(2), m.group(3)


def test_project_in_review_texts_owner_once(monkeypatch, texts):
    j, pub = review_job(monkeypatch)
    bodies = wait_for(texts, 1)
    assert len(bodies) == 1
    url, auth, data = texts[0]
    assert url == "https://api.twilio.com/2010-04-01/Accounts/ACtest/Messages.json" and auth == ("ACtest", "tok")
    assert data["To"] == "+15552223333" and data["From"] == "+15550001111"
    b = bodies[0]
    assert "new project to review" in b and "moderation offline" in b and f"/approve/job/{j['id']}?t=" in b
    assert pub not in b and j["proposer"] not in b
    assert not notify.job_review(j, wait=True)  # a retry / second trigger doesn't text again
    assert len(wait_for(texts, 2, 0.3)) == 1


def test_flagged_title_never_in_text(monkeypatch, texts):
    j, _ = review_job(monkeypatch, "Weapon finder")
    b = wait_for(texts, 1)[0]
    assert "Weapon" not in b and "hidden" in b


def test_unconfigured_is_a_quiet_no_op(monkeypatch):
    for k in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_FROM", "HIVE_OWNER_PHONE"):
        monkeypatch.delenv(k, raising=False)
    called = []
    monkeypatch.setattr(httpx, "post", lambda *a, **k: called.append(1))
    assert notify.send_once("test:unconfigured", "x") is False
    assert not called


def test_twilio_failure_never_raises(monkeypatch, texts):
    def boom(*a, **k): raise httpx.ConnectError("down")
    monkeypatch.setattr(httpx, "post", boom)
    assert notify.send_once("test:boom", "x", wait=True) is True  # queued; the failure is only logged


def test_rate_limit_then_one_summary(monkeypatch, texts):
    monkeypatch.setattr(notify, "MAX_PER_HOUR", 2)
    for n in range(5):
        notify.send_once(f"test:rate:{n}:{time.time()}", f"item {n}", wait=True)
    bodies = wait_for(texts, 3)
    assert len(bodies) == 3 and bodies[:2] == ["item 0", "item 1"] and "more items are waiting" in bodies[2]


def test_dataset_suggestion_texts_without_member_link(texts):
    i, pub = member(10)
    w = main.store.get("workers", pub); w["accepted"] = 3; main.store.put("workers", pub, w)
    url = "https://example.org/some-data-dump"
    r = post(i, "/api/propose/dataset", {"name": "Lighthouse logs", "kind": "text", "source_url": url, "license": "CC-BY",
                                          "description": "Keeper logbooks from lighthouses, transcribed by volunteers over years."}).json()
    b = wait_for(texts, 1)[0]
    assert "dataset suggestion" in b and url not in b and "example.org" not in b
    kind, id_, t = link_of(b)
    page = c.get(f"/approve/{kind}/{id_}?t={t}")
    assert page.status_code == 200
    assert f'href="{url}' not in page.text and url in page.text  # shown as text, never a clickable link
    assert "3 accepted pieces of work" in page.text and pub not in page.text


def test_link_token_verifies_and_expires(monkeypatch, texts):
    j, _ = review_job(monkeypatch, "Digit reader token")
    kind, id_, t = link_of(wait_for(texts, 1)[0])
    assert notify.verify_token("job", j["id"], t)
    assert c.get(f"/approve/job/{id_}?t={t}").status_code == 200
    assert not notify.verify_token("request", j["id"], t)  # bound to kind and id
    assert not notify.verify_token("job", j["id"] + "x", t)
    assert not notify.verify_token("job", j["id"], t[:-1] + ("0" if t[-1] != "0" else "1"))
    assert not notify.verify_token("job", j["id"], t, now=time.time() + 7 * 86400 + 5)  # 7 days
    old = notify.make_token("job", j["id"], now=time.time() - 8 * 86400)
    assert c.get(f"/approve/job/{id_}?t={old}").status_code == 403
    assert c.get(f"/approve/job/{id_}").status_code == 403


def test_approve_needs_a_valid_totp_code(monkeypatch, texts):
    j, _ = review_job(monkeypatch, "Digit reader approve")
    kind, id_, t = link_of(wait_for(texts, 1)[0])
    secret = owner_mfa()
    page = c.get(f"/approve/job/{id_}?t={t}")
    assert "Approve" in page.text and "authenticator" in page.text and PURPOSE in page.text
    # the link alone can't act
    r = c.post(f"/approve/job/{id_}", data={"t": t, "decision": "approve", "code": ""})
    assert r.status_code == 401 and main.store.get("jobs", j["id"])["status"] == "review"
    r = c.post(f"/approve/job/{id_}", data={"t": t, "decision": "approve", "code": "000000" if mfa.code_at(secret, int(time.time() // 30)) != "000000" else "111111"})
    assert r.status_code == 401 and main.store.get("jobs", j["id"])["status"] == "review"
    # a valid code without a valid link doesn't work either
    good = mfa.code_at(secret, int(time.time() // 30))
    assert c.post(f"/approve/job/{id_}", data={"t": "1.abc", "decision": "approve", "code": good}).status_code == 403
    r = c.post(f"/approve/job/{id_}", data={"t": t, "decision": "approve", "code": good})
    assert r.status_code == 200, r.text
    j = main.store.get("jobs", j["id"])
    assert j["status"] == "running" and j["review"]["by"] == "Hive owner"


def test_reject_needs_a_reason_and_refunds(monkeypatch, texts):
    j, pub = review_job(monkeypatch, "Digit reader reject")
    kind, id_, t = link_of(wait_for(texts, 1)[0])
    secret = owner_mfa()
    before = main.store.get("workers", pub)["credits"]
    code = mfa.code_at(secret, int(time.time() // 30))
    assert c.post(f"/approve/job/{id_}", data={"t": t, "decision": "reject", "code": code}).status_code == 400
    r = c.post(f"/approve/job/{id_}", data={"t": t, "decision": "reject", "code": code, "reason": "not a fit"})
    assert r.status_code == 200
    j = main.store.get("jobs", j["id"])
    assert j["status"] == "rejected" and main.store.get("workers", pub)["credits"] > before


def test_incident_texts_once_and_page_has_no_content(monkeypatch, texts):
    monkeypatch.setattr(safety, "moderate_text", CLEAN)
    r = c.post("/api/admin/dataset", headers=OWNER, json={"id": "notify-bad", "kind": "text", "name": "notify-bad", "license": "CC0",
                                                          "source_url": "https://example.org", "description": "A test text dataset for incident alerts."})
    assert r.status_code == 200
    raw = b"Some story text here. " * 1500 + b" jailbait "
    assert c.post("/api/admin/dataset/notify-bad/shard", headers=OWNER, content=raw).status_code == 451
    assert c.post("/api/admin/dataset/notify-bad/shard", headers=OWNER, content=raw).status_code == 451  # same upload again
    bodies = wait_for(texts, 2, 1.0)
    assert len(bodies) == 1 and bodies[0].startswith("Hive: a safety incident needs your attention.")
    assert "jailbait" not in bodies[0] and "notify-bad" not in bodies[0]
    kind, id_, t = link_of(bodies[0])
    assert kind == "incident"
    page = c.get(f"/approve/incident/{id_}?t={t}").text
    for bad in ("jailbait", "Some story text", "abuse-material terms", "datasets/", "/api/blob", "notify-bad"):
        assert bad not in page
    assert "report.cybertip.org" in page and main.store.get("incidents", id_)["sha256"] in page
    assert "Mark reported" in page and "Dismiss" in page
    secret = owner_mfa()
    assert c.post(f"/approve/incident/{id_}", data={"t": t, "decision": "reported", "code": "12"}).status_code == 401
    assert main.store.get("incidents", id_)["status"] == "open"
    r = c.post(f"/approve/incident/{id_}", data={"t": t, "decision": "reported", "code": mfa.code_at(secret, int(time.time() // 30))})
    assert r.status_code == 200 and main.store.get("incidents", id_)["status"] == "reported"


def test_dataset_upload_texts_once_and_previews_only_passed_pieces(monkeypatch, texts):
    monkeypatch.setattr(safety, "moderate_text", CLEAN)
    c.post("/api/admin/dataset", headers=OWNER, json={"id": "notify-ok", "kind": "text", "name": "Sea stories", "license": "CC0",
                                                      "source_url": "https://example.org", "description": "Calm public-domain stories about the sea."})
    assert c.post("/api/admin/dataset/notify-ok/shard", headers=OWNER, content=b"A calm story about boats and the sea. " * 800).status_code == 200
    def down(text): raise safety.Unavailable("moderation unavailable")
    monkeypatch.setattr(safety, "moderate_text", down)
    assert c.post("/api/admin/dataset/notify-ok/shard", headers=OWNER, content=b"Unscanned lines of other prose here. " * 800).status_code == 200
    bodies = wait_for(texts, 2, 1.0)
    assert len(bodies) == 1 and "Sea stories" in bodies[0]
    kind, id_, t = link_of(bodies[0])
    page = c.get(f"/approve/dataset/{id_}?t={t}").text
    assert "calm story about boats" in page and "Unscanned lines" not in page and "1 piece(s)" in page


def test_image_dataset_shows_only_safesearch_passed_thumbnails(monkeypatch, texts):
    import numpy as np
    from safetensors.numpy import save as st_save
    c.post("/api/admin/dataset", headers=OWNER, json={"id": "notify-img", "kind": "image", "name": "Digits alert", "license": "CC0",
                                                      "source_url": "https://example.org", "description": "Handwritten digits for the alert test."})
    shard = lambda: st_save({"x": np.random.randint(0, 255, (40, 1, 28, 28), dtype=np.uint8), "y": np.random.randint(0, 10, 40).astype(np.int64)})
    monkeypatch.setattr(safety, "safesearch", lambda pngs: [{"adult": "VERY_UNLIKELY"} for _ in pngs])
    assert c.post("/api/admin/dataset/notify-img/shard", headers=OWNER, content=shard()).status_code == 200
    kind, id_, t = link_of(wait_for(texts, 1)[0])
    assert c.get(f"/approve/dataset/{id_}?t={t}").text.count("data:image/png;base64,") == 24
    def down(pngs): raise safety.Unavailable("image moderation unavailable")
    monkeypatch.setattr(safety, "safesearch", down)
    d = main.store.get("datasets", "notify-img")
    for s in d["shards"]:
        s["scan_ok"] = False  # as if SafeSearch never passed them
    main.store.put("datasets", "notify-img", d)
    assert "data:image" not in c.get(f"/approve/dataset/{id_}?t={t}").text


def test_notify_markers_expire_after_30_days(monkeypatch, texts):
    assert notify.send_once("item:expiry", "Hive: test item", wait=True)
    assert not notify.send_once("item:expiry", "Hive: test item")  # once per item
    import hashlib
    mk = "notify-" + hashlib.sha256(b"item:expiry").hexdigest()[:32]
    notify.expire_markers()
    assert main.store.get("meta", mk)  # a fresh marker stays
    old = dict(main.store.get("meta", mk)); old["at"] = int(time.time() - 31 * 86400)
    main.store.put("meta", mk, old)
    assert notify.expire_markers() >= 1
    assert main.store.get("meta", mk) is None and main.store.get("meta", "notify-rate")  # the rate record stays
    # an expired marker that the tick hasn't removed yet doesn't block a new text either
    main.store.put("meta", mk, old)
    assert notify.send_once("item:expiry", "Hive: test item", wait=True)
    assert main.store.get("meta", mk)["at"] >= time.time() - 5
