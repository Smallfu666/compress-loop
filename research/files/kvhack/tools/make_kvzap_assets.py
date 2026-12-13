"""Write kvhack/solutions/assets.pt from the pinned KVzap-Linear checkpoint.

Usage: python tools/make_kvzap_assets.py [dst]

The checkpoint is nvidia/KVzap-linear-Qwen3-8B at revision bfb0a917 (Apache-2.0). The revision, the sha256 of
model.safetensors and the config are checked before anything is written, so a moved revision fails loudly instead
of silently changing the scorer. assets.pt holds one [8, 4096] weight and one [8] bias per layer, in float32:
that is nn.Linear(4096, 8) per layer, which is what KVzapModel builds when config.hidden_dim is null and what
KVzapPress.score applies to the attention layer's input hidden states.
"""
import hashlib
import json
import os
import sys

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

REPO = "nvidia/KVzap-linear-Qwen3-8B"
REVISION = "bfb0a917"
WEIGHTS = "model.safetensors"
SHA256 = "5644c68015805da08fea883a39da0ca4ef0102f6e62f0e2ea3fb76b3ad2a36d3"
CONFIG = {"input_dim": 4096, "output_dim": 8, "n_modules": 36, "hidden_dim": None, "model_type": "kvzap"}
HERE = os.path.dirname(os.path.abspath(__file__))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(dst):
    cfg = json.load(open(hf_hub_download(REPO, "config.json", revision=REVISION)))
    got = {k: cfg.get(k) for k in CONFIG}
    if got != CONFIG:
        raise SystemExit(f"{REPO}@{REVISION}: config is {got}, expected {CONFIG}")
    src = hf_hub_download(REPO, WEIGHTS, revision=REVISION)
    digest = sha256(src)
    if digest != SHA256:
        raise SystemExit(f"{src}: sha256 {digest}, expected {SHA256} for {REPO}@{REVISION}")
    sd = load_file(src)
    n, heads, dim = CONFIG["n_modules"], CONFIG["output_dim"], CONFIG["input_dim"]
    want = {f"layers.{i}.{p}" for i in range(n) for p in ("weight", "bias")}
    if set(sd) != want:
        raise SystemExit(f"unexpected tensors: {sorted(set(sd) ^ want)}")
    w = torch.stack([sd[f"layers.{i}.weight"] for i in range(n)]).float()
    b = torch.stack([sd[f"layers.{i}.bias"] for i in range(n)]).float()
    if tuple(w.shape) != (n, heads, dim) or tuple(b.shape) != (n, heads):
        raise SystemExit(f"shapes {tuple(w.shape)}, {tuple(b.shape)} do not match the config")
    torch.save({"w": w, "b": b, "source": f"{REPO}@{REVISION}", "sha256": SHA256, "license": "Apache-2.0"}, dst)
    # torch.save names the archive after the destination file, so the file's own sha256 only repeats for the same
    # file name; the payload hash is what identifies the weights.
    payload = hashlib.sha256(w.numpy().tobytes() + b.numpy().tobytes()).hexdigest()
    print(f"source {REPO}@{REVISION} {WEIGHTS} sha256={digest} size={os.path.getsize(src)}")
    print(f"config input_dim={CONFIG['input_dim']} output_dim={CONFIG['output_dim']} n_modules={n} "
          f"hidden_dim={CONFIG['hidden_dim']} license=Apache-2.0")
    print(f"wrote {dst} sha256={sha256(dst)} size={os.path.getsize(dst)} payload_sha256={payload}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "solutions", "assets.pt"))
