"""f8_check: the negative control, in the part that needs no model and no assets.

Three claims, checked mechanically:

1. #758's own compress.py sha is reproduced from the c29 sources (2b3e83b3553c...).
2. The candidate differs from #758's source in exactly three removed lines and four added ones plus the appended
   block, and the two methods it renamed -- `_select` -> `_select_plain`, `compress` -> `_compress_plain` -- are
   *byte-identical* to #758's, so the codec path cannot have changed.
3. With KVH_NOTES=0 the patched `compress()` hands #758's `_compress_plain()` the same cache object (no copy, no
   edit) and `_select()` with no window returns exactly `_select_plain()`'s mask.

The byte-identity of the coded object itself (torch.save sha on a real prefill) is `notes/f8_control.py`, which needs
#758's assets.pt; this file is what can be proved before that file arrives.

    python notes/f8_check.py [--f2 <path>] [--tmp ~/tmp/f8_c29]
"""
import argparse
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f8_pack as P  # noqa: E402

WT = os.path.dirname(os.path.dirname(HERE))
F2_DEFAULT = os.environ.get("F2_NOTES", os.path.expanduser(
    "~/compress-loop-worktrees/f2-notes/kvhack/solutions/f2_notes.py"))
KNOWN_REMOVED = {"    def _select(self, S, nsink, nbody, ntail):",
                 "    def compress(self, kv, queries, info):"}
KNOWN_ADDED = {"import sys", "    def _select_plain(self, S, nsink, nbody, ntail):",
               "    def _compress_plain(self, kv, queries, info):",
               "        self._notes_init(model, tokenizer)"}


def load(name, text, path):
    """Load from a real file: inspect.getsource needs one, and the point of check 2 is to read the code back."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(text)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f2", default=F2_DEFAULT)
    ap.add_argument("--tmp", default=os.path.join(os.environ.get("TMPDIR", os.path.expanduser("~/tmp")), "f8_c29"))
    a = ap.parse_args()
    fails = []

    ctx_dir = P.c29_sources(WT, a.tmp)
    ctx = P.packer(ctx_dir)
    base = P.base_758(ctx_dir)
    baked, _ = ctx["bake"](base, dict(P.C29_SETTINGS, KVH_KEEP="0.2"))
    ref = ctx["drop_unused"](ctx["inline_codec"](baked, open(os.path.join(ctx_dir, "solutions", "tcoder.py")).read()))
    ok758 = P.sha(ref) == P.SOURCE_758
    print(f"1. 758 rebuild sha {P.sha(ref)[:16]}... {'OK' if ok758 else 'MISMATCH'}")
    if not ok758:
        fails.append("758 rebuild")

    text, info = P.build(WT, a.tmp, ".20", 0, 4, a.f2)
    n, diff = P.diff_lines(ref, text)
    removed = [x[1:] for x in diff if x[0] == "-" and not x.startswith("---")]
    added = [x[1:] for x in diff if x[0] == "+" and not x.startswith("+++")]
    # 758's own code must survive verbatim and in order: every line of the expected head appears in the candidate
    # in the same order, and the only lines that are new are the inserted block. A subsequence test is what says
    # "nothing was deleted or rewritten", which a line counter cannot.
    head = ref
    for old, new_ in (("    def _select(self, S, nsink, nbody, ntail):",
                       "    def _select_plain(self, S, nsink, nbody, ntail):"),
                      ("    def compress(self, kv, queries, info):",
                       "    def _compress_plain(self, kv, queries, info):"),
                      ("\nimport zlib\n", "\nimport zlib\nimport sys\n")):
        if old not in head:
            fails.append(f"anchor {old!r}")
        head = head.replace(old, new_, 1)
    i = head.index("        self.seen = {}")
    j = head.index("\n", i) + 1
    head = head[:j] + "        self._notes_init(model, tokenizer)\n" + head[j:]
    hl, tl = head.splitlines(), text.splitlines()
    k, extra = 0, []
    for ln in tl:
        if k < len(hl) and ln == hl[k]:
            k += 1
        else:
            extra.append(ln)
    stray_r = [x for x in removed if x not in KNOWN_REMOVED]
    blk = set(info["block_text"].splitlines())
    baked_ok = lambda x: (not x.strip()) or x == "import sys" or "int('" in x or x.strip().endswith("= ''")
    odd = [x for x in extra if x not in blk and not baked_ok(x)]   # baked literals and blank separators only
    slack = len(tl) - len(hl) - info["block_lines"]
    new_lines = len(tl) - len(hl)
    print(f"2. 758 lines present in order: {k}/{len(hl)}; {new_lines} new lines = block {info['block_lines']} "
          f"+ {slack} separators/baked literals; removed {len(removed)} (known {len(removed) - len(stray_r)}); "
          f"stray {stray_r[:2]} odd {odd[:2]}")
    if k != len(hl) or len(removed) != 2 or stray_r or odd or not 0 <= slack <= 3:
        fails.append("758's source did not survive the patch intact")

    A = load("f8_ref", ref, os.path.join(a.tmp, "ref758.py"))
    B = load("f8_cand", text, os.path.join(a.tmp, "cand.py"))
    have = [n for n in ("_notes_init", "_note_rows", "_with_notes", "_select", "compress", "_select_plain",
                        "_compress_plain") if hasattr(B.KVCompressor, n)]
    print(f"   candidate class has {len(have)}/7 patched members: {have}")
    if len(have) != 7:
        fails.append("the appended block is not inside the class")
    import inspect
    for old, new in (("_select", "_select_plain"), ("compress", "_compress_plain")):
        sa = inspect.getsource(getattr(A.KVCompressor, old)).replace("def " + old, "def X")
        sb = inspect.getsource(getattr(B.KVCompressor, new)).replace("def " + new, "def X")
        same = sa == sb
        print(f"   {old} -> {new}: body identical to 758: {same} ({len(sa)} chars)")
        if not same:
            fails.append(f"{old} body changed")

    # 3. dispatch: with notes=0 the patched compress must call 758's body with the same object
    c = object.__new__(B.KVCompressor)
    c.notes, c._win, c.streams, c.model, c.tok = 0, None, 4, None, None
    kv = [(torch.zeros(1, 2, 8, 4), torch.zeros(1, 2, 8, 4))]
    got = {}

    def spy(k, q, i):
        got["kv"], got["same"] = k, k is kv
        return "plain"

    c._compress_plain = spy
    out = c.compress(kv, ["q"], {"context_length": 8, "input_ids": torch.zeros(1, 8, dtype=torch.long)})
    print(f"3. notes=0 -> _compress_plain called with the same object: {out == 'plain' and got.get('same')}")
    if not (out == "plain" and got.get("same")):
        fails.append("notes=0 does not delegate to the untouched body")

    # _select with no window is exactly 758's mask; with a window it is 758's mask plus the window
    S = torch.randn(2, 2, 40)
    for keep in (0.2, 0.16):
        d = dict(keep=keep, unit="head")
        a1 = object.__new__(A.KVCompressor)
        b1 = object.__new__(B.KVCompressor)
        for o in (a1, b1):
            o.__dict__.update(d)
        b1._win = None
        m1 = a1._select(S.clone(), 4, 36, 8)
        m2 = b1._select(S.clone(), 4, 36, 8)
        same = torch.equal(m1, m2)
        b1._win = (10, 14)
        m3 = b1._select(S.clone(), 4, 36, 8)
        win_ok = bool(m3[..., 10:14].all()) and int(m3.sum()) == int(m1.sum()) + int((~m1[..., 10:14]).sum())
        print(f"   keep {keep}: no-window identical {same}; window forced {win_ok} "
              f"(slots {int(m1.sum())} -> {int(m3.sum())})")
        if not same or not win_ok:
            fails.append(f"_select window at keep {keep}")

    print("CHECK " + ("OK" if not fails else "FAILED: " + "; ".join(fails)))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
