"""Build the launch catalog: download public datasets, clean them, split into
hashed shards, and register them with a Hive server through the admin API.

  python tools/ingest.py http://127.0.0.1:8080 ADMIN_TOKEN [--seed-jobs]
"""
import gzip, io, sys, urllib.request
from pathlib import Path
import numpy as np, requests
from safetensors.numpy import save as st_save

DL = Path(__file__).resolve().parents[1] / ".downloads"
UA = {"User-Agent": "hive-dataset-ingest/0.1"}

GUTENBERG = {  # all public domain in the US
    1342: "Pride and Prejudice", 84: "Frankenstein", 11: "Alice's Adventures in Wonderland",
    1661: "The Adventures of Sherlock Holmes", 98: "A Tale of Two Cities", 2701: "Moby Dick",
    74: "The Adventures of Tom Sawyer", 120: "Treasure Island", 345: "Dracula", 1260: "Jane Eyre",
    16: "Peter Pan", 55: "The Wonderful Wizard of Oz", 36: "The War of the Worlds", 35: "The Time Machine",
    174: "The Picture of Dorian Gray", 1400: "Great Expectations",
}


def fetch(url, name):
    DL.mkdir(exist_ok=True)
    p = DL / name
    if not p.exists():
        print("  downloading", url)
        r = requests.get(url, headers=UA, timeout=300); r.raise_for_status()
        p.write_bytes(r.content)
    return p.read_bytes()


def strip_gutenberg(t: str) -> str:
    s = t.find("*** START OF"); s = t.find("\n", s) + 1 if s >= 0 else 0
    e = t.find("*** END OF"); e = e if e >= 0 else len(t)
    return t[s:e].strip().replace("\r\n", "\n")


def text_shards(raw: bytes, size):
    raw = raw.decode("utf-8", "ignore").encode("ascii", "ignore")  # byte model: keep it to plain ASCII
    val, train = raw[:250_000], raw[250_000:]
    return val, [train[i:i + size] for i in range(0, len(train), size) if len(train[i:i + size]) > 100_000]


def idx(raw):
    b = gzip.decompress(raw)
    nd = b[3]
    dims = [int.from_bytes(b[4 + 4 * i:8 + 4 * i], "big") for i in range(nd)]
    return np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(dims)


def main():
    server, tok = sys.argv[1].rstrip("/"), sys.argv[2]
    H = {"Authorization": f"Bearer {tok}"}
    if requests.get(f"{server}/api/admin/me", headers=H).status_code == 401:  # production: two-step sign-in
        code = input("6-digit code from your authenticator app: ").strip()
        r = requests.post(f"{server}/api/admin/login", json={"token": tok, "code": code})
        if not r.ok or "session" not in r.json():
            sys.exit(f"sign-in failed: {r.text} (turn on two-step sign-in on the admin page first)")
        H = {"Authorization": f"Bearer {r.json()['session']}"}

    def reg(meta, val, shards, notes):
        requests.post(f"{server}/api/admin/dataset", json=meta, headers=H).raise_for_status()
        r = requests.post(f"{server}/api/admin/dataset/{meta['id']}/shard?val=1", data=val, headers=H); r.raise_for_status()
        for s in shards:
            r = requests.post(f"{server}/api/admin/dataset/{meta['id']}/shard", data=s, headers=H); r.raise_for_status()
        requests.post(f"{server}/api/admin/review", json={"kind": "dataset", "id": meta["id"], "decision": "approve",
                      "notice_days": 0, "notes": notes}, headers=H).raise_for_status()
        print(f"  {meta['id']}: {len(shards)} shards + validation shard")

    print("TinyStories")
    raw = fetch("https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt", "tinystories-valid.txt")
    val, shards = text_shards(raw.replace(b"<|endoftext|>", b"\n\n"), 1_500_000)
    reg({"id": "tinystories", "name": "TinyStories (GPT-4 written, validation split)", "kind": "text",
         "source_url": "https://huggingface.co/datasets/roneneldan/TinyStories", "license": "CDLA-Sharing-1.0",
         "description": "Short, simple children's stories using words a 3–4 year old knows, written by GPT-4 for "
                        "research on how small language models learn coherent English (Eldan & Li, 2023)."},
        val, shards, "Launch catalog. Synthetic children's stories, screened: no explicit content, no personal data.")

    print("Gutenberg classics")
    books = []
    for gid, title in GUTENBERG.items():
        books.append(strip_gutenberg(fetch(f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt", f"pg{gid}.txt").decode("utf-8", "ignore")))
    val, shards = text_shards("\n\n".join(books).encode(), 1_000_000)
    reg({"id": "gutenberg-classics", "name": "Gutenberg classics (16 public-domain novels)", "kind": "text",
         "source_url": "https://www.gutenberg.org/", "license": "Public domain (US)",
         "description": "Sixteen classic novels from Project Gutenberg with license headers removed: "
                        + ", ".join(GUTENBERG.values()) + "."},
        val, shards, "Launch catalog. Public-domain literature.")

    print("MNIST")
    base = "https://ossci-datasets.s3.amazonaws.com/mnist/"
    X = idx(fetch(base + "train-images-idx3-ubyte.gz", "mnist-x.gz"))[:, None]
    Y = idx(fetch(base + "train-labels-idx1-ubyte.gz", "mnist-y.gz")).astype(np.int64)
    val = st_save({"x": np.ascontiguousarray(X[:2000]), "y": Y[:2000]})
    shards = [st_save({"x": np.ascontiguousarray(X[i:i + 5800]), "y": np.ascontiguousarray(Y[i:i + 5800])}) for i in range(2000, 60000, 5800)]
    reg({"id": "mnist", "name": "MNIST handwritten digits", "kind": "image",
         "source_url": "http://yann.lecun.com/exdb/mnist/", "license": "CC BY-SA 3.0",
         "description": "60,000 small grayscale images of handwritten digits 0–9 with labels; the classic first "
                        "dataset for image classification research."},
        val, shards, "Launch catalog. Handwritten digits only.")

    if "--seed-jobs" in sys.argv:
        jobs = [
            {"id": "storyteller-3m", "title": "Storyteller 3M", "purpose": "A 3-million-parameter byte-level language "
             "model trained on TinyStories, to measure how far a tiny model trained by volunteers can get at writing "
             "coherent simple English. Weights released openly when finished.",
             "recipe": {"arch": "tiny-gpt", "config": {"n_layer": 4, "n_head": 4, "n_embd": 256, "block_size": 256},
                        "dataset": "tinystories", "train": {"lr": 1e-3, "batch_size": 16, "local_steps": 100, "rounds": 300, "updates_per_round": 4}}},
            {"id": "digit-reader", "title": "Digit reader", "purpose": "A small convolutional network that recognises "
             "handwritten digits. The network's calibration job: easy to verify, finishes fast, shows the whole "
             "pipeline works end to end.",
             "recipe": {"arch": "small-cnn", "config": {"channels": 1, "size": 28, "classes": 10, "width": 32},
                        "dataset": "mnist", "train": {"lr": 1e-3, "batch_size": 64, "local_steps": 60, "rounds": 40, "updates_per_round": 3}}},
            {"id": "classics-3m", "title": "Classics 3M", "purpose": "The same 3M byte-level model trained on "
             "public-domain 19th-century novels instead, to compare what style and vocabulary a tiny model picks up "
             "from literary text versus children's stories.",
             "recipe": {"arch": "tiny-gpt", "config": {"n_layer": 4, "n_head": 4, "n_embd": 256, "block_size": 256},
                        "dataset": "gutenberg-classics", "train": {"lr": 1e-3, "batch_size": 16, "local_steps": 100, "rounds": 300, "updates_per_round": 4}}},
        ]
        for j in jobs:
            requests.post(f"{server}/api/admin/job", json=j, headers=H).raise_for_status()
            requests.post(f"{server}/api/admin/review", json={"kind": "job", "id": j["id"], "decision": "approve",
                          "notes": "Hive Commons launch model."}, headers=H).raise_for_status()
            print("  job", j["id"])


if __name__ == "__main__":
    main()
