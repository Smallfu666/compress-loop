"""Build 4k-16k MRCR items (openai/mrcr) in the bench2 item format, with a fixed dev/validation/test split."""
import argparse
import hashlib
import json
import os

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

REVISION = "f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d"
TOKENIZER = ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218")
SEED = "kvh-mrcr"
BANDS = ((4096, 8192), (8192, 16384))
SPLITS = (("dev", 4), ("validation", 4), ("test", 6))  # items per needle count and length band


def rank(source_id):
    return hashlib.sha256(f"{SEED}|{source_id}".encode()).hexdigest()


def flatten(messages):
    # The harness compresses one user turn, so the conversation is written out as text and only the final request,
    # which is fed after decompress, stays outside it.
    body = "\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages[:-1])
    return ("Below is a conversation between a user and an assistant. Read it, then follow the final request.\n\n"
            + body), f"\n\nFinal request: {messages[-1]['content']}"


def rows(needles, tok):
    for part in (0, 1):
        path = hf_hub_download("openai/mrcr", f"{needles}needle/{needles}needle_{part}.parquet", repo_type="dataset",
                               revision=REVISION)
        table = pq.read_table(path, filters=[("n_chars", "<", 120000)]).to_pylist()
        for r in table:
            context, question = flatten(json.loads(r["prompt"]))
            n = len(tok(context, add_special_tokens=False).input_ids)
            if not BANDS[0][0] <= n <= BANDS[-1][1]:
                continue
            sha = hashlib.sha256(context.encode()).hexdigest()
            yield dict(context=context, question=question, answer_prefix="", answer=[r["answer"]],
                       task=f"mrcr_{needles}needle", source="mrcr",
                       random_string_to_prepend=r["random_string_to_prepend"],
                       max_new_tokens=len(tok(r["answer"], add_special_tokens=False).input_ids) + 64,
                       ctx_tokens=n, context_sha256=sha, source_id=f"{needles}|{r['desired_msg_index']}|{sha[:16]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/mrcr")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(TOKENIZER[0], revision=TOKENIZER[1])
    os.makedirs(a.out, exist_ok=True)
    split = {name: [] for name, _ in SPLITS}
    used = set()
    for needles in (2, 4, 8):
        pool = sorted(rows(needles, tok), key=lambda r: rank(r["source_id"]))
        for lo, hi in BANDS:
            band = [r for r in pool if lo <= r["ctx_tokens"] < hi + (hi == BANDS[-1][1])]
            for name, count in SPLITS:
                take = [r for r in band if r["context_sha256"] not in used][:count]
                used.update(r["context_sha256"] for r in take)
                for r in take:
                    r["split"] = name
                    r["id"] = f"{r['task']}-{lo}-{r['context_sha256'][:10]}"
                split[name] += take
            print(f"{needles} needles, {lo}-{hi}: {len(band)} in band")
    for name, items in split.items():
        path = os.path.join(a.out, f"mrcr-{name}.jsonl")
        with open(path, "w") as f:
            for r in items:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(items), hashlib.sha256(open(path, "rb").read()).hexdigest()[:12])


if __name__ == "__main__":
    main()
