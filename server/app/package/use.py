"""Run a Hive model on your own computer.

  pip install torch safetensors pillow
  python use.py "Once upon a time"      # text models: continue some text
  python use.py picture.png             # image models: say what's in a picture
"""
import json, sys
from pathlib import Path
import torch
from safetensors.torch import load_file
from hive_model import build

HERE = Path(__file__).resolve().parent
card = json.loads((HERE / "model.json").read_text())
model = build(card["arch"], card["config"])
missing, unexpected = model.load_state_dict(load_file(HERE / "weights.safetensors"), strict=False)
assert not unexpected and all(m.endswith("head.weight") for m in missing), (missing, unexpected)
model.eval()

arg = " ".join(sys.argv[1:]) or ("Once upon a time" if card["arch"] == "tiny-gpt" else "")
if card["arch"] == "tiny-gpt":
    print(model.generate(arg.encode(), n=300, temperature=0.8))
else:
    from PIL import Image, ImageOps
    if not arg:
        sys.exit("give a picture: python use.py picture.png")
    c = card["config"]
    img = Image.open(arg).convert("L" if c.get("channels", 1) == 1 else "RGB")
    img = ImageOps.fit(img, (c.get("size", 28),) * 2)
    if card.get("invert_light_background") and sum(img.convert("L").tobytes()) / (img.width * img.height) > 127:
        img = ImageOps.invert(img)  # MNIST digits are white on black
    x = torch.tensor(bytearray(img.tobytes()), dtype=torch.float32) / 255
    x = x.view(img.height, img.width, -1).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        p = torch.softmax(model(x), -1)[0]
    labels = card.get("labels") or [str(i) for i in range(len(p))]
    for v, i in zip(*p.topk(min(3, len(p)))):
        print(f"{labels[i]:>12}  {v.item():.0%}")
