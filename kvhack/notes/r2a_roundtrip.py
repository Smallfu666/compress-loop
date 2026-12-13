"""r2a round-trip + byte proof: parent vs the two-level allocation, same captured KV, same harness."""
import importlib.util
import json
import os
import sys

import torch

torch.set_num_threads(2)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAP = os.path.expanduser("~/tmp/compress-hackathon-prep/kv1211/autocache-search/captured")
ASSETS = os.path.expanduser("~/compress-loop-worktrees/p1-pca145/out/p1_pca145_b3/assets.pt")
os.environ["KVH_PCA_ASSETS"] = ASSETS
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(path, name, kv, tag):
    mod = load(path, name)
    comp = mod.KVCompressor(None, None)
    n = kv[0][0].shape[2]
    c = comp.compress(kv, None, {})
    buf = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"r2a_{tag}.pt")
    torch.save(c, buf)
    size = os.path.getsize(buf)
    back = torch.load(buf, map_location="cpu", weights_only=False)
    out = comp.decompress(back)
    finite = all(bool(torch.isfinite(p[j]).all()) for p in out for j in (0, 1))
    shapes = [(tuple(p[0].shape), tuple(p[1].shape)) for p in out[:1]]
    orig = sum(p[j].numel() * 2 for p in kv for j in (0, 1))
    rec = {"tag": tag, "n": n, "save_bytes": size, "B_per_token": round(size / n, 1),
           "ratio": round(orig / size, 2), "finite": finite, "shapes": shapes,
           "len_ok": all(p[j].shape[2] == n for p in out for j in (0, 1)),
           "steps": [float(x) for x in c["steps"]]}
    os.remove(buf)
    return rec, out, comp


def main():
    kv = torch.load(os.path.join(CAP, "generic4k.pt"), map_location="cpu", weights_only=True)["layers"]
    out = {}
    for tag, path in (("parent", "kvhack/solutions/r2a_parent.py"),
                      ("r2a", "kvhack/solutions/r2a_alloc.py")):
        rec, dec, comp = run(path, f"m_{tag}", kv, tag)
        print(json.dumps(rec))
        out[tag] = (rec, dec)
    # how much of the decode is bit-identical to the parent (the outer components should be untouched)
    pa, ra = out["parent"][1], out["r2a"][1]
    same = sum(1 for i in range(len(pa)) for j in (0, 1) if torch.equal(pa[i][j], ra[i][j]))
    print(json.dumps({"identical_layer_kind_slices": same, "of": 2 * len(pa)}))
    # tail-only reconstruction check: compare the outer-component contribution
    json.dump({k: v[0] for k, v in out.items()},
              open(os.path.join(ROOT, "kvhack/notes/r2a_roundtrip.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
