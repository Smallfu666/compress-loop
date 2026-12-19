import argparse
import hashlib
import os
from pathlib import Path

import torch

from solutions import closed_loop as codec


def fingerprint(kv):
    digest = hashlib.sha256()
    for pair in kv:
        for t in pair:
            digest.update(t.contiguous().view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def encode(encoder, directory):
    import pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    import harness
    from notes.context_ar2.run import record
    from solutions import palu_ar2

    directory.mkdir(exist_ok=False)
    path = os.environ["AR_MODEL"]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda",
                                                local_files_only=True, attn_implementation="kvh").eval()
    source = Path(harness.DATA) / "wikitext-2-raw-v1/train-00000-of-00001.parquet"
    text = "\n".join(pq.read_table(source, columns=["text"])["text"].to_pylist()[:4000])
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids[:, 16384:20480].cuda()
    assert ids.shape == (1, 4096)
    cache = DynamicCache()
    model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    kv = [(layer.keys, layer.values) for layer in cache.layers]
    trace = []
    wire = encoder.compress(kv, None, None, trace=trace)
    torch.save(wire, directory / "wire.pt")
    expected = fingerprint(encoder.decompress(wire))
    truth = torch.cat([palu_ar2.stream(kv, j) for j in range(2)], 2)
    recovered = encoder._loop(len(wire[1]), packed=wire[1])
    errors = []
    for i, (pair, u, _, _) in enumerate(encoder.params):
        x = (truth[i] - encoder.mean[i]) * encoder.scale[i]
        diff = x - codec.prediction(trace[:i], pair)
        trunc = diff - (diff @ u.float()) @ u.float().T
        torch.testing.assert_close(recovered[i], trace[i] / encoder.scale[i] + encoder.mean[i], rtol=0, atol=0)
        errors.append(torch.stack([((v / encoder.scale[i]).view(-1, 2, 1024)**2).sum((0, 2))
                                   for v in (x, diff, trunc, x - trace[i])]))
    summed = torch.stack(errors).sum(0)
    ratios = summed[1:] / summed[0]
    record("diagnostic", centered_nmse=ratios.tolist(), expected=expected,
           payload=(directory / "wire.pt").stat().st_size)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("encode", "decode"))
    parser.add_argument("asset", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    codec_instance = codec.KVCompressor(args.asset)
    if args.mode == "encode":
        encode(codec_instance, args.directory)
    else:
        wire = torch.load(args.directory / "wire.pt", map_location="cpu", weights_only=True)
        print(fingerprint(codec_instance.decompress(wire)))


if __name__ == "__main__":
    main()
