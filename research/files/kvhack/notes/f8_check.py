"""f8_check: the negative controls that need neither a model nor #758's assets.

1. #758's own compress.py sha is reproduced from the c29 sources (2b3e83b3553c...).
2. The candidate contains #758's source intact: every line of the expected head (758 plus the known edits) appears
   in the candidate in the same order, so nothing was deleted or rewritten behind our back.
3. What the patch claims:
   - notes build: the two renamed methods (`_select` -> `_select_plain`, `compress` -> `_compress_plain`) are
     byte-identical to #758's, the class carries all seven patched members, and with KVH_NOTES=0 `compress()` hands
     `_compress_plain()` the same cache object while `_select()` with no window returns exactly 758's mask.
   - keep-rule build: `_select` differs from #758's by exactly one line (the slot count), `_keep_at` exists, and
     `decompress` does not read the rule at all (the mask in the object carries the shape).
4. keep-rule: with a constant rule (0.2,0.2,0.2) the slot count and the mask are identical to #758 at every n from
   512 to 32768; with a varying rule the slot count is the interpolated keep's count and the forced tail is still
   kept.  The interpolation is recomputed here independently of the code under test.

The byte identity of the coded object (torch.save sha on a real prefill) is `notes/f8_control.py`, which needs
#758's assets.pt.

    python notes/f8_check.py                 # the keep-rule build (demo rule)
    python notes/f8_check.py --notes 0       # same
    python notes/f8_check.py --notes 256     # the notes build
"""
import argparse
import importlib.util
import inspect
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f8_pack as P  # noqa: E402

WT = os.path.dirname(os.path.dirname(HERE))
F2_DEFAULT = os.environ.get("F2_NOTES", os.path.expanduser(
    "~/compress-loop-worktrees/f2-notes/kvhack/solutions/f2_notes.py"))
F10_DEFAULT = os.environ.get("F10_SRC", os.path.expanduser(
    "~/compress-loop-worktrees/f2-notes/kvhack/solutions/f10_lenkeep.py"))
F10_SPEC = "4k:.20,8k:.17,16k:.14"
M_LINE_758 = "        m = min(total, max(int(round(self.keep * total)), "


def load(name, text, path):
    """Load from a real file: inspect.getsource needs one, and the point is to read the code back."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(text)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_path(name, path):
    """Import a file where it lives: F10's module resolves tcoder from its own directory, so it must not be copied."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def expected_head(ref, keep_rule, notes):
    """#758's source with exactly the edits the build is allowed to make, for the subsequence test."""
    head = ref
    if keep_rule:
        i = head.index("        self.keep = float(")
        j = head.index("\n", i) + 1
        head = head[:j] + f"        self.keep_rule = {keep_rule}\n" + head[j:]
        head = head.replace(M_LINE_758, "        m = min(total, max(int(round(self._keep_at(nbody + nsink) * total)), ", 1)
    if notes:
        for old, new in (("    def _select(self, S, nsink, nbody, ntail):",
                          "    def _select_plain(self, S, nsink, nbody, ntail):"),
                         ("    def compress(self, kv, queries, info):",
                          "    def _compress_plain(self, kv, queries, info):"),
                         ("\nimport zlib\n", "\nimport zlib\nimport sys\n")):
            if old not in head:
                raise SystemExit(f"anchor {old!r} missing")
            head = head.replace(old, new, 1)
        i = head.index("        self.seen = {}")
        j = head.index("\n", i) + 1
        head = head[:j] + "        self._notes_init(model, tokenizer)\n" + head[j:]
    return head


def expect_keep(n, rule):
    """The rule as F10 defines it, recomputed here: knots at 4096/8192/16384, linear in n, held at the ends."""
    if n <= 4096:
        return rule[0]
    if n >= 16384:
        return rule[2]
    return rule[0] + (rule[1] - rule[0]) * (n - 4096) / (8192 - 4096) if n <= 8192 else \
        rule[1] + (rule[2] - rule[1]) * (n - 8192) / (16384 - 8192)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", type=int, default=0)
    ap.add_argument("--f2", default=F2_DEFAULT)
    ap.add_argument("--keep-rule", default="0.2,0.18,0.14")
    ap.add_argument("--tmp", default=os.path.join(os.environ.get("TMPDIR", os.path.expanduser("~/tmp")), "f8_c29"))
    ap.add_argument("--f10", default=F10_DEFAULT)
    a = ap.parse_args()
    fails = []

    ctx_dir = P.c29_sources(WT, a.tmp)
    ctx = P.packer(ctx_dir)
    base = P.base_758(ctx_dir)
    baked, _ = ctx["bake"](base, dict(P.C29_SETTINGS, KVH_KEEP="0.2"))
    ref = ctx["drop_unused"](ctx["inline_codec"](baked, open(os.path.join(ctx_dir, "solutions", "tcoder.py")).read()))
    print(f"1. 758 rebuild sha {P.sha(ref)[:16]}... {'OK' if P.sha(ref) == P.SOURCE_758 else 'MISMATCH'}")
    if P.sha(ref) != P.SOURCE_758:
        fails.append("758 rebuild")

    rule = a.keep_rule if not a.notes else None
    text, info = P.build(WT, a.tmp, ".20", a.notes, 4, a.f2 if a.notes else None, "", None, rule)
    rule_lit = info["keep_rule"]
    head = expected_head(ref, rule_lit, a.notes)
    hl, tl = head.splitlines(), text.splitlines()
    k = 0
    for ln in tl:
        if k < len(hl) and ln == hl[k]:
            k += 1
    new_lines = len(tl) - len(hl)
    print(f"2. expected-head lines present in order: {k}/{len(hl)}; {new_lines} new lines "
          f"(patch block {info['block_lines']}); sha256 {info['sha256'][:16]}...")
    # the notes block is assembled from F2's file with blank separators around it; the keep-rule block is exact
    slack_ok = (new_lines == info["block_lines"]) if not a.notes else (0 <= new_lines - info["block_lines"] <= 3)
    if k != len(hl) or not slack_ok:
        fails.append("the candidate is not #758 plus the expected edits")

    A = load("f8_ref", ref, os.path.join(a.tmp, "ref758.py"))
    B = load("f8_cand", text, os.path.join(a.tmp, "cand.py"))
    if a.notes:
        have = [n for n in ("_notes_init", "_note_rows", "_with_notes", "_select", "compress", "_select_plain",
                            "_compress_plain") if hasattr(B.KVCompressor, n)]
        print(f"3. candidate class has {len(have)}/7 patched members")
        if len(have) != 7:
            fails.append("the appended block is not inside the class")
        for old, new in (("_select", "_select_plain"), ("compress", "_compress_plain")):
            sa = inspect.getsource(getattr(A.KVCompressor, old)).replace("def " + old, "def X")
            sb = inspect.getsource(getattr(B.KVCompressor, new)).replace("def " + new, "def X")
            print(f"   {old} -> {new}: byte-identical to 758 {sa == sb} ({len(sa)} chars)")
            if sa != sb:
                fails.append(f"{old} body changed")
        c = object.__new__(B.KVCompressor)
        c.notes, c._win, c.streams, c.model, c.tok = 0, None, 4, None, None
        kv = [(torch.zeros(1, 2, 8, 4), torch.zeros(1, 2, 8, 4))]
        got = {}

        def spy(k_, q, i):
            got["same"] = k_ is kv
            return "plain"

        c._compress_plain = spy
        out = c.compress(kv, ["q"], {"context_length": 8, "input_ids": torch.zeros(1, 8, dtype=torch.long)})
        print(f"   notes=0 -> _compress_plain gets the same object: {out == 'plain' and got.get('same')}")
        if not (out == "plain" and got.get("same")):
            fails.append("notes=0 does not delegate to the untouched body")
        S = torch.randn(2, 2, 40)
        for keep in (0.2, 0.16):
            r1, b1 = object.__new__(A.KVCompressor), object.__new__(B.KVCompressor)
            for o in (r1, b1):
                o.__dict__.update(keep=keep, unit="head")
            b1._win = None
            m1, m2 = r1._select(S.clone(), 4, 36, 8), b1._select(S.clone(), 4, 36, 8)
            b1._win = (10, 14)
            m3 = b1._select(S.clone(), 4, 36, 8)
            win_ok = bool(m3[..., 10:14].all()) and int(m3.sum()) == int(m1.sum()) + int((~m1[..., 10:14]).sum())
            print(f"   keep {keep}: no-window identical {torch.equal(m1, m2)}; window forced {win_ok}")
            if not torch.equal(m1, m2) or not win_ok:
                fails.append(f"_select window at keep {keep}")
    else:
        sa = inspect.getsource(A.KVCompressor._select).splitlines()
        sb = inspect.getsource(B.KVCompressor._select).splitlines()
        diff = [x for x in zip(sa, sb) if x[0] != x[1]]
        has = hasattr(B.KVCompressor, "_keep_at")
        dec = inspect.getsource(B.KVCompressor.decompress)
        clean_dec = "self.keep" not in dec and "_keep_at" not in dec
        print(f"3. _select differs from 758 by {len(diff)} line(s) (+{len(sb) - len(sa)} lines); _keep_at {has}; "
              f"decompress ignores the rule {clean_dec}")
        for x in diff:
            print(f"     758: {x[0].strip()}\n     new: {x[1].strip()}")
        if len(diff) != 1 or not has or not clean_dec:
            fails.append("the keep-rule patch is not the one slot-count line")

    # 4. the rule itself: constant rule == 758 exactly; varying rule == the interpolated count, tail still forced
    const, _ = P.build(WT, a.tmp, ".20", 0, 4, None, "", None, "0.2,0.2,0.2")
    demo, _ = P.build(WT, a.tmp, ".20", 0, 4, None, "", None, a.keep_rule)
    C = load("f8_const", const, os.path.join(a.tmp, "cand_const.py"))
    D = load("f8_demo", demo, os.path.join(a.tmp, "cand_demo.py"))
    rule = [float(x) for x in a.keep_rule.split(",")]
    bad = []
    for n in (512, 1024, 2048, 4096, 6144, 8192, 12288, 16384, 20480, 32768):
        nsink, nbody = min(4, n), max(n - 4, 0)
        ntail = min(128, nbody)
        S = torch.randn(3, 2, n)
        o = dict(keep=0.2, unit="head")
        r = object.__new__(A.KVCompressor)
        r.__dict__.update(o)
        c = object.__new__(C.KVCompressor)
        c.__dict__.update(o, keep_rule=(0.2, 0.2, 0.2))
        d = object.__new__(D.KVCompressor)
        d.__dict__.update(o, keep_rule=tuple(rule))
        m_r, m_c = r._select(S.clone(), nsink, nbody, ntail), c._select(S.clone(), nsink, nbody, ntail)
        m_d = d._select(S.clone(), nsink, nbody, ntail)
        total = 3 * 2 * nbody
        want = min(total, max(int(round(expect_keep(n, rule) * total)), 3 * 2 * ntail))
        tail_ok = all(bool(m_d[l, h, nbody - ntail:].all()) for l in range(3) for h in range(2))
        same = torch.equal(m_r, m_c)
        print(f"   n={n:6d} keep@n={expect_keep(n, rule):.4f} slots 758={int(m_r.sum()):6d} const={int(m_c.sum()):6d} "
              f"(mask identical {same}) demo={int(m_d.sum()):6d} (want {want}, tail forced {tail_ok})")
        if not (same and int(m_c.sum()) == int(m_r.sum()) and int(m_d.sum()) == want and tail_ok):
            bad.append(n)
    print("4. keep-rule: constant rule reproduces 758's count and mask at every n; varying rule follows the "
          "interpolation and keeps the forced tail")
    if bad:
        fails.append(f"keep-rule at n={bad}")

    # 5. F10 agreement: the rule must give the SAME keep float and therefore the SAME slot count and mask as
    #    f10_lenkeep.py's keep_at/parse_spec, imported here rather than hand-computed.
    f10 = load_path("f10_lenkeep", a.f10)
    knots = f10.parse_spec(F10_SPEC)
    same_rule = [float(x) for x in a.keep_rule.split(",")] == [k[1] for k in knots]
    print(f"5. F10 spec {F10_SPEC} -> knots {knots}; comparing an f8 build of the same triple "
          f"({same_rule}, --keep-rule is {a.keep_rule})")
    f10triple = ",".join(f"{k[1]:g}" for k in knots)
    agree, _ = P.build(WT, a.tmp, ".20", 0, 4, None, "", None, f10triple)
    DT = load("f8_f10triple", agree, os.path.join(a.tmp, "cand_f10triple.py"))
    mismatch = []
    for n in (2000, 4096, 5000, 6144, 8192, 10000, 12288, 16384, 20000, 22000):
        k10 = f10.keep_at(knots, n)
        f8i = object.__new__(DT.KVCompressor)
        f8i.__dict__.update(keep=0.2, unit="head", keep_rule=tuple(k[1] for k in knots))
        k8 = f8i._keep_at(n)
        nsink, nbody = min(4, n), max(n - 4, 0)
        ntail = min(128, nbody)
        S = torch.randn(3, 2, n)
        f1 = object.__new__(f10.KVCompressor)
        f1.__dict__.update(keep=k10, unit="head")
        m10 = f1._select(S.clone(), nsink, nbody, ntail)
        m8 = f8i._select(S.clone(), nsink, nbody, ntail)
        ok = (k10 == k8) and torch.equal(m10, m8) and int(m10.sum()) == int(m8.sum())
        print(f"   n={n:6d} keep f10={k10!r} f8={k8!r} equal={k10 == k8} slots f10={int(m10.sum()):6d} "
              f"f8={int(m8.sum()):6d} mask identical={torch.equal(m10, m8)}")
        if not ok:
            mismatch.append(n)
    if mismatch:
        fails.append(f"f8 and f10 disagree at n={mismatch}")
    else:
        print("   f8 and f10 agree: same keep float, same slot count, same mask at every n tested")
    print("CHECK " + ("OK" if not fails else "FAILED: " + "; ".join(fails)))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
