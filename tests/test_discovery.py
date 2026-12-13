"""Discovery: robots.txt, sitemap.xml, llms-full.txt, server-rendered model pages, page meta, noindex on run.app."""
import json, os, re, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "server")]
os.environ.setdefault("HIVE_DATA", tempfile.mkdtemp())
os.environ["OTEL_SDK_DISABLED"] = "true"
import pytest
from fastapi.testclient import TestClient
from app import main

c = TestClient(main.app)
STATIC = ROOT / "server" / "app" / "static"
REC = {"arch": "small-cnn", "config": {"channels": 1, "size": 28, "classes": 10, "width": 8}, "dataset": "x",
       "train": {"lr": 0.001, "batch_size": 16, "local_steps": 10, "rounds": 2, "updates_per_round": 1, "outer_lr": 0.7, "outer_momentum": 0.9}}


@pytest.fixture(autouse=True)
def _cleanup():
    """The fake jobs here have no real dataset: remove them so later tests never lease them."""
    yield
    for j in list(main.store.all("jobs")):
        if j["id"].startswith("disc-"):
            main.store.delete("jobs", j["id"])


def job(jid, status, title, purpose="Read handwritten digits <so people can see> how small models learn.", kind="commons"):
    main.store.put("jobs", jid, {"id": jid, "title": title, "purpose": purpose, "status": status, "kind": kind,
                                 "recipe": REC, "created": 1765500000, "history": [{"round": 1, "val_loss": 1.23456}],
                                 "contributors": {"a": 1, "b": 1}, "accepted": 7, "weights_blob": f"jobs/{jid}/w"})


def test_robots_allows_all_and_names_the_sitemap():
    r = c.get("/robots.txt")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    assert "User-agent: *" in r.text and "Allow: /" in r.text
    assert "Sitemap: https://thehivenet.web.app/sitemap.xml" in r.text


def test_sitemap_lists_public_pages_and_reviewed_models_only():
    job("disc-live", "running", "Disc live model")
    job("disc-review", "review", "Disc unreviewed")
    job("disc-rejected", "rejected", "Disc rejected")
    job("disc-ops", "running", "Disc ops", kind="ops")
    r = c.get("/sitemap.xml")
    assert r.status_code == 200 and "xml" in r.headers["content-type"]
    locs = re.findall(r"<loc>(.*?)</loc>", r.text)
    for p in ("/", "/faq.html", "/models.html", "/contribute.html", "/download.html", "/learn.html"):
        assert "https://thehivenet.web.app" + p in locs
    assert "https://thehivenet.web.app/model.html?id=disc-live" in locs
    assert not any(x in r.text for x in ("disc-review", "disc-rejected", "disc-ops", "admin.html", "review.html"))
    for p in locs:  # every page in the sitemap exists
        path = p.removeprefix("https://thehivenet.web.app")
        assert c.get(path).status_code == 200, path


def test_llms_full_has_guide_skill_api_faq_and_models():
    job("disc-full", "done", "Disc finished model")
    r = c.get("/llms-full.txt")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    t = r.text
    assert "__SERVER__" not in t
    assert "install.sh | sh -s -- --share gentle --start" in t  # llms.txt
    assert "name: hive" in t  # SKILL.md
    assert "# Public HTTP API" in t and "GET /api/jobs:" in t and "/api/admin" not in t
    assert "Is Hive like BOINC or Folding@home" in t and "Mac mini" in t
    assert "Disc finished model" in t and "/api/jobs/disc-full/package.zip" in t


def test_models_page_is_server_rendered_and_escaped():
    job("disc-ssr", "running", "Disc <b>SSR</b> model")
    job("disc-hidden", "review", "Disc hidden proposal")
    r = c.get("/models.html")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert 'href="/model.html?id=disc-ssr"' in r.text and "Disc &lt;b&gt;SSR&lt;/b&gt; model" in r.text
    assert "&lt;so people can see&gt;" in r.text and "Disc hidden proposal" not in r.text
    assert 'id="groups"' in r.text and 'H.api("/api/jobs")' in r.text  # the JS app is still there
    assert '<script src="/js/site.js"></script>' in r.text


def test_model_page_has_its_own_title_meta_and_facts():
    job("disc-one", "running", "Disc one model", purpose="Learn \"quoted\" things & more.")
    r = c.get("/model.html?id=disc-one")
    assert r.status_code == 200
    assert "<title>Disc one model · Hive</title>" in r.text
    assert '<h1 id="title">Disc one model</h1>' in r.text
    assert '<link rel="canonical" href="https://thehivenet.web.app/model.html?id=disc-one">' in r.text
    assert 'property="og:description" content="Learn &quot;quoted&quot; things &amp; more."' in r.text
    assert "Contributors" in r.text and "1.235" in r.text and "/api/jobs/disc-one/package.zip" in r.text
    assert 'name="robots"' not in r.text
    assert "/js/playground.js" in r.text  # the JS app still loads


def test_model_page_unknown_unreviewed_and_plain():
    assert c.get("/model.html?id=nope-missing").status_code == 404
    assert c.get("/model.html?id=../../etc").status_code == 404
    job("disc-rej", "rejected", "Disc rej")
    assert c.get("/model.html?id=disc-rej").status_code == 404
    job("disc-rev", "review", "Disc rev")
    r = c.get("/model.html?id=disc-rev")
    assert r.status_code == 200 and '<meta name="robots" content="noindex">' in r.text
    assert c.get("/model.html").status_code == 200


def test_noindex_only_on_run_app_and_link_header_on_html():
    r = c.get("/faq.html", headers={"host": "hive-abc123-uc.a.run.app"})
    assert r.headers.get("x-robots-tag") == "noindex"
    r = c.get("/faq.html", headers={"host": "hive-abc123-uc.a.run.app", "x-forwarded-host": "thehivenet.web.app"})
    assert "x-robots-tag" not in r.headers  # through Firebase Hosting
    r = c.get("/faq.html", headers={"host": "thehivenet.web.app"})
    assert "x-robots-tag" not in r.headers
    assert 'rel="llms-txt"' in r.headers["link"] and "</llms.txt>" in r.headers["link"]
    assert "link" not in c.get("/api/stats").headers


def test_every_public_page_has_unique_meta():
    titles, descs = set(), set()
    for f in sorted(STATIC.glob("*.html")):
        s = f.read_text()
        head = s[:s.index("</head>")]
        if f.name in ("admin.html", "review.html"):
            assert 'name="robots" content="noindex' in head, f.name
            continue
        t = re.search(r"<title>(.*?)</title>", head).group(1)
        d = re.search(r'<meta name="description" content="([^"]*)"', head).group(1)
        assert t not in titles and d not in descs, f.name
        titles.add(t); descs.add(d)
        path = "/" if f.name == "index.html" else "/" + f.name
        assert f'<link rel="canonical" href="https://thehivenet.web.app{path}">' in head, f.name
        for prop in ("og:title", "og:description", "og:url", "og:image"):
            assert f'property="{prop}"' in head, (f.name, prop)
        assert 'name="twitter:card"' in head, f.name
        for block in re.findall(r'<script type="application/ld\+json">(.*?)</script>', head, re.S):
            json.loads(block)
    assert (STATIC / "og.png").exists()


def test_faq_json_ld_matches_the_visible_questions():
    s = (STATIC / "faq.html").read_text()
    ld = json.loads(re.search(r'<script type="application/ld\+json">(.*?)</script>', s, re.S).group(1))
    assert ld["@type"] == "FAQPage"
    visible = [re.sub(r"<[^>]+>", "", h) for h in re.findall(r'<h2 id="[^"]+">(.*?)</h2>', s)]
    import html
    assert [q["name"] for q in ld["mainEntity"]] == [html.unescape(v) for v in visible]
    text = " ".join(q["acceptedAnswer"]["text"] for q in ld["mainEntity"])
    for must in ("BOINC", "Mac mini", "1.25", "50-credit", "uvx hivenet", "/plugin install hive@hive", "/llms.txt", "IP addresses"):
        assert must in text or must in s, must
    r = c.get("/faq.html")
    assert r.status_code == 200 and "Questions and answers" in r.text
