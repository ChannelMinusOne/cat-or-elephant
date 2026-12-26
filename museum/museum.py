"""Takes the program to the museum: ten famous pictures from Wikimedia Commons, five answers each.

python museum/museum.py out/museum.csv      (from the folder above)
"""
import csv, hashlib, io, os, sys, time, urllib.parse, urllib.request
import numpy as np, torch
from PIL import Image
from torchvision.models import AlexNet_Weights
sys.path.insert(0, os.getcwd())
import look

names = AlexNet_Weights.IMAGENET1K_V1.meta["categories"]
torch.set_num_threads(os.cpu_count())
program = look.program()
os.makedirs(os.path.dirname(sys.argv[1]) or ".", exist_ok=True)
with open(sys.argv[1], "w", newline="", encoding="utf-8") as f:
    out = csv.writer(f)
    out.writerow(["picture", "by", "year", "width", "height", "sha256", "says", "then", "file"])
    for line in open("museum/pictures.tsv", encoding="utf-8").read().splitlines()[1:]:
        picture, by, year, file = line.split("\t")
        url = "https://commons.wikimedia.org/wiki/Special:FilePath/" + urllib.parse.quote(file) + "?width=960"
        raw = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "museum/1.0"}), timeout=60).read()
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        top = [names[i] for i in program(np.array(im)).topk(5).indices.tolist()]
        out.writerow([picture, by, year, *im.size, hashlib.sha256(raw).hexdigest(), top[0], "; ".join(top[1:]), file])
        print(f"{picture}: {', '.join(top)}", flush=True)
        time.sleep(1)
