"""Build a short-answer LongBench subset in the RULER item format (context, question, answer_prefix, answer, task,
max_new_tokens), keeping prompts whose length suits the contest (about 4k-16k Qwen tokens)."""
import json
import os
import random
import sys
import zipfile

src, dst = sys.argv[1], sys.argv[2]
HEAD = {
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n",
    "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n",
    "musique": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n",
    "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n",
    "passage_retrieval_en": "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n",
}
TAIL = {
    "hotpotqa": "\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {q}",
    "2wikimqa": "\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {q}",
    "musique": "\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {q}",
    "triviaqa": "\n\n{q}",
    "passage_retrieval_en": "\n\nThe following is an abstract.\n\n{q}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.",
}
PREFIX = {"passage_retrieval_en": "The answer is: ", "triviaqa": "Answer:"}
NEW = {"passage_retrieval_en": 32, "triviaqa": 32}
out = []
with zipfile.ZipFile(src) as z:
    for task in HEAD:
        rows = [json.loads(l) for l in z.read(f"data/{task}.jsonl").decode().splitlines()]
        rows = [r for r in rows if 3000 <= r["length"] <= 11000]
        random.Random(task).shuffle(rows)
        for r in rows:
            out.append(dict(context=HEAD[task] + r["context"], question=TAIL[task].format(q=r["input"]),
                            answer_prefix=PREFIX.get(task, "Answer:"), answer=r["answers"], task="lb_" + task,
                            max_new_tokens=NEW.get(task, 32), words=r["length"]))
        print(task, len(rows))
with open(dst, "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
