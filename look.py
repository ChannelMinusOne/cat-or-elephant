"""Shows pictures with the shape of one thing and the skin of another to a program without a neural net.

look.py pictures MODEL out.csv [--part k/n] [--first N]
look.py check out.csv [--count N]
look.py count FILE...
"""
import argparse, collections, csv, gzip, hashlib, io, os, re, sys, tarfile, time, urllib.request

PROGRAM = "https://raw.githubusercontent.com/Trinkle23897/beating-neural-nets/637675ab302b9c74a90518fcf62396720a11e8bc/"
WEIGHTS = "https://media.githubusercontent.com/media/Trinkle23897/beating-neural-nets/637675ab302b9c74a90518fcf62396720a11e8bc/"
SHA = "a4464d7572c30c4390dc0676ef354e207d60446f52ada644ebe590c4a21ff001"
PICTURES = "https://github.com/rgeirhos/texture-vs-shape"
COMMIT = "ccd0c01d42c0a8a834e90ec141e7f24fa915dc23"
V2 = "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz"


def get(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        for tries in range(4):
            try:
                with urllib.request.urlopen(url, timeout=120) as r, open(path + ".part", "wb") as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                os.replace(path + ".part", path)
                break
            except OSError as e:
                print("again:", e, flush=True)
                time.sleep(5)
    return path


def program():
    """The program Astra wrote, in 32-bit numbers on the processor."""
    import torch
    src = open(get(PROGRAM + "imagenet/6.3/model/model.py", "program/model.py"), encoding="utf-8").read()
    data = get(WEIGHTS + "imagenet/6.3/model/data.pt", "program/data.pt")
    assert hashlib.sha256(open(data, "rb").read()).hexdigest() == SHA, "other weights than the published ones"
    swaps = [(".half()", ".float()"), ("dtype=t.half", "dtype=t.float32"), ("map_location='cuda:0'", "map_location='cpu'"),
             (",out_dtype=t.float32", "")]
    for a, b in swaps:
        assert a in src, a
        src = src.replace(a, b)
    space = {"__name__": "astra"}
    exec(compile(src, "model.py", "exec"), space)
    state = torch.load(data, map_location="cpu", weights_only=True)
    state = [state[0]] + [{k: v.float() if v.dtype == torch.float16 else v for k, v in part.items()} for part in state[1:]]
    seen = space["Recognizer"](state)
    big = space["expand"](seen.par)                # the 1,000 x 239,072 table, built once and not for every photo
    space["expand"] = lambda p: big

    @torch.inference_mode()
    def scores(rgb):
        from PIL import Image
        p = space["rectangle"](Image.fromarray(rgb), seen.cfg["sizes"][0])
        u = space["observe"](torch.from_numpy(p.copy()).unsqueeze(0), seen.cfg, seen.d, seen.axes)
        q = space["unit"](space["code"](u).float() - seen.par["center"])
        return space["classify"](q, seen.par, seen.cfg)[0]
    return scores


def net(name):
    import torch
    from torchvision import models
    from PIL import Image
    w = {"alexnet": models.AlexNet_Weights.IMAGENET1K_V1, "resnet18": models.ResNet18_Weights.IMAGENET1K_V1,
         "resnet50": models.ResNet50_Weights.IMAGENET1K_V1}[name]
    m, prep = models.get_model(name, weights=w).eval(), w.transforms()

    @torch.inference_mode()
    def scores(rgb):
        return m(prep(Image.fromarray(rgb)).unsqueeze(0))[0]
    return scores


def classes():
    f = get(PROGRAM + "imagenet/6.3/evaluation/classes.csv", "program/classes.csv")
    return [r["wnid"] for r in sorted(csv.DictReader(open(f)), key=lambda r: int(r["class_id"]))]


def things():
    """The 16 things and their ImageNet classes, read from the paper's own file."""
    src = open("texture-vs-shape/code/helper/human_categories.py", encoding="utf-8").read()
    names = re.findall(r'"(\w+)"', src[src.index("return sorted(["):src.index("])", src.index("return sorted(["))])
    ids = {}
    for n in names:
        block = re.search(r"\n    " + n + r"\s*=\s*\[(.*?)\]", src, re.S).group(1)
        ids[n] = re.findall(r"n\d{8}", block)
    assert len(ids) == 16 and all(ids.values()), {k: len(v) for k, v in ids.items()}
    wn = classes()
    return {k: [wn.index(x) for x in v if x in wn] for k, v in ids.items()}


def pictures(a):
    import numpy as np, torch
    from PIL import Image
    torch.set_num_threads(os.cpu_count())
    what = things()
    print({k: len(v) for k, v in what.items()}, flush=True)
    scores = program() if a.model == "program" else net(a.model)
    root = "texture-vs-shape/stimuli"
    files = []
    for kind in ("style-transfer-preprocessed-512", "filled-silhouettes", "edges", "visualisation-stimuli"):
        for d, _, fs in os.walk(os.path.join(root, kind)):
            files += [os.path.join(d, f).replace("\\", "/") for f in fs if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    files.sort(key=lambda f: hashlib.sha256(f.encode()).hexdigest())
    k, n = map(int, a.part.split("/"))
    files = files[k::n][:a.first]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "set", "picture", "shape", "skin", "says", "says_2019", "top5", "seconds"])
        for i, p in enumerate(files):
            t0 = time.time()
            s = scores(np.array(Image.open(p).convert("RGB")))
            best = {t: float(s[ix].max()) for t, ix in what.items()}
            chance = s.softmax(0)                  # the 2019 way, for nets that give probabilities
            mean = {t: float(chance[ix].mean()) for t, ix in what.items()}
            kind, name = p.split("/")[2], os.path.splitext(p.split("/")[-1])[0]
            m = re.match(r"([a-z]+)\d*-([a-z]+)\d*", name)
            shape = m.group(1) if m else re.match(r"[a-z]*", name).group(0)
            w.writerow([a.model, kind, name, shape, m.group(2) if m else "", max(best, key=best.get),
                        "" if a.model == "program" else max(mean, key=mean.get), " ".join(map(str, s.topk(5).indices.tolist())), round(time.time() - t0, 2)])
            f.flush()
            if i < 3 or i % 50 == 0:
                print(i, name, max(best, key=best.get), round(time.time() - t0, 2), "s", flush=True)


def check(a):
    """The same photos, our run against the answers Weng published."""
    import numpy as np, torch
    from PIL import Image, ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    torch.set_num_threads(os.cpu_count())
    rows = {r["sha256"]: r for r in csv.DictReader(gzip.open(get(PROGRAM + "imagenet/6.3/evaluation/v2.csv.gz", "program/v2.csv.gz"), "rt"))}
    want = set(sorted(rows)[:a.count])             # sorted by checksum, so nobody picked them
    scores = program()
    same = right = theirs = five = n = 0
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f, tarfile.open(get(V2, "v2.tar.gz")) as tar:
        w = csv.writer(f)
        w.writerow(["sha256", "true_class", "published", "ours"])
        for m in tar:
            if not m.isfile():
                continue
            b = tar.extractfile(m).read()
            h = hashlib.sha256(b).hexdigest()
            if h not in want:
                continue
            r, top = rows[h], scores(np.array(Image.open(io.BytesIO(b)).convert("RGB"))).topk(5).indices.tolist()
            pub = [int(r[f"pred{i}"]) for i in range(1, 6)]
            w.writerow([h, r["true_class"], " ".join(map(str, pub)), " ".join(map(str, top))])
            n += 1
            same += top[0] == pub[0]
            five += top == pub
            right += top[0] == int(r["true_class"])
            theirs += pub[0] == int(r["true_class"])
    print(f"{n} photos: same first answer {same}, same five in the same order {five}, right {right} (published {theirs})", flush=True)
    assert n and same / n > .97, "this is not the same program"


def count(a):
    rows = [r for f in a.files for r in csv.DictReader(open(f, encoding="utf-8")) if "says" in r]
    for model in sorted({r["model"] for r in rows}):
        mine = [r for r in rows if r["model"] == model]
        x = [r for r in mine if r["set"].startswith("style") and r["shape"] != r["skin"]]
        c = collections.Counter("shape" if r["says"] == r["shape"] else "skin" if r["says"] == r["skin"] else "neither" for r in x)
        part = c["shape"] / max(1, c["shape"] + c["skin"])
        print(f"\n{model}: {len(x)} pictures, shape {c['shape']}, skin {c['skin']}, neither {c['neither']} -> shape {part:.1%} of the time")
        if x and x[0].get("says_2019"):
            c = collections.Counter("shape" if r["says_2019"] == r["shape"] else "skin" if r["says_2019"] == r["skin"] else "neither" for r in x)
            print(f"  counted the 2019 way: shape {c['shape']}, skin {c['skin']}, neither {c['neither']} -> shape {c['shape'] / max(1, c['shape'] + c['skin']):.1%} of the time")
        for kind in ("filled-silhouettes", "edges"):
            y = [r for r in mine if r["set"] == kind]
            if y:
                print(f"  {kind}: {sum(r['says'] == r['shape'] for r in y)} of {len(y)} right")
        by = collections.defaultdict(collections.Counter)
        for r in x:
            by[r["shape"]]["shape" if r["says"] == r["shape"] else "skin" if r["says"] == r["skin"] else "neither"] += 1
        print("  by shape:", "  ".join(f"{k} {v['shape']}/{v['skin']}" for k, v in sorted(by.items())))
        for r in mine:
            if {r["shape"], r["skin"]} == {"cat", "elephant"}:
                print("   ", r["set"][:5], r["picture"], "->", r["says"], "|", r["top5"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="do", required=True)
    q = s.add_parser("pictures"); q.add_argument("model"); q.add_argument("out"); q.add_argument("--part", default="0/1"); q.add_argument("--first", type=int)
    q = s.add_parser("check"); q.add_argument("out"); q.add_argument("--count", type=int, default=200)
    q = s.add_parser("count"); q.add_argument("files", nargs="+")
    a = p.parse_args()
    globals()[a.do](a)
