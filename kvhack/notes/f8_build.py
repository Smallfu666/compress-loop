"""One command per candidate: (keep, notes N, instruction version) -> compress.py + assets.pt + SHA256SUMS.

    python notes/f8_build.py --keep .20 --notes 0   --out out/f8_k20_n0     # the negative control build
    python notes/f8_build.py --keep .20 --notes 256 --out out/f8_k20_n256 --assets /path/to/758/assets.pt

It first reproduces #758's own compress.py sha from the c29 sources (2b3e83b3553c...); if that fails nothing else is
built, because a candidate that is not #758's source is not a candidate (the board's 7.4 P gap between two locally
bit-identical keep .20 codecs).  Then it patches, bakes, and prints the diff against #758's source, line for line.

The instruction version is F2's file itself: --f2 points at their kvhack/solutions/f2_notes.py (default: the F2
worktree), which is read and never written, so a change they make to the note streams arrives here on the next build.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f8_pack as P  # noqa: E402

WT = os.path.dirname(os.path.dirname(HERE))  # the worktree root
F2_DEFAULT = os.environ.get("F2_NOTES", os.path.expanduser(
    "~/compress-loop-worktrees/f2-notes/kvhack/solutions/f2_notes.py"))


def f2_commit(path):
    d = os.path.dirname(os.path.dirname(os.path.dirname(path)))  # .../f2-notes
    try:
        import subprocess
        return subprocess.run(["git", "-C", d, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or "?"
    except Exception:
        return "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", default=".20")
    ap.add_argument("--notes", type=int, default=0)
    ap.add_argument("--keep-rule", default="", help="three keeps for 4k,8k,16k: linear in log2(n), clamped "
                                                    "(e.g. 0.2,0.18,0.14); no notes code is added")
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--f2", default=F2_DEFAULT)
    ap.add_argument("--assets", default="", help="758's assets.pt (sha 190b6691...); copied next to compress.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref758", action="store_true", help="write #758's own rebuild (sha 2b3e83b3...) instead of a "
                                                          "candidate: the reference the byte-identity control needs")
    ap.add_argument("--tmp", default=os.path.join(os.environ.get("TMPDIR", os.path.expanduser("~/tmp")), "f8_c29"))
    ap.add_argument("--show-diff", action="store_true")
    a = ap.parse_args()

    ctx_dir = P.c29_sources(WT, a.tmp)
    ctx = P.packer(ctx_dir)
    base = P.base_758(ctx_dir)
    settings = dict(P.C29_SETTINGS, KVH_KEEP="0.2")
    baked, _ = ctx["bake"](base, settings)
    ref = ctx["drop_unused"](ctx["inline_codec"](baked, open(os.path.join(ctx_dir, "solutions", "tcoder.py")).read()))
    got = P.sha(ref)
    print(f"758 rebuild: sha256={got} ({len(ref.encode())} B) {'OK' if got == P.SOURCE_758 else 'MISMATCH'}")
    if got != P.SOURCE_758:
        raise SystemExit("the c29 rebuild is not #758; refusing to build a candidate on it")
    if a.ref758:
        os.makedirs(a.out, exist_ok=True)
        p = os.path.join(a.out, "compress.py")
        open(p, "w").write(ref)
        print(f"wrote {p} sha256={got} bytes={len(ref.encode())} (this is #758's own source)")
        return

    text, info = P.build(WT, a.tmp, a.keep, a.notes, a.streams, a.f2 if a.notes else None,
                         f2_commit(a.f2) if a.notes else "", a.assets or None, a.keep_rule or None)
    n, diff = P.diff_lines(ref, text)
    p = P.write_candidate(a.out, text, info, a.assets or None)
    print(f"wrote {p} sha256={info['sha256']} bytes={info['bytes']} keep={info['keep']} "
          f"keep_rule={info['keep_rule'] or '-'} notes={info['notes']} streams={info['streams']}")
    print(f"diff vs 758 source: {n} changed lines ({sum(1 for x in diff if x[0] == '+' and not x.startswith('+++'))} "
          f"added, {sum(1 for x in diff if x[0] == '-' and not x.startswith('---'))} removed); "
          f"patch block {info['block_lines']} lines; f2 "
          f"{(os.path.basename(a.f2) + '@' + info['f2_commit']) if info['notes'] else '-'}")
    if a.assets:
        print(f"assets.pt sha256={info['assets_sha256']} bytes={info['assets_bytes']} "
              f"matches_758={info['assets_matches_758']}")
        if not info["assets_matches_758"]:
            print("WARNING: " + info["assets_warning"])
    else:
        print("assets.pt: not supplied (pass --assets <758's assets.pt>); the byte-identity control needs it")
    if a.show_diff:
        sys.stdout.write("\n".join(diff) + "\n")
    print("NEXT: python notes/f8_control.py --a <758 compress.py> --b " + os.path.join(a.out, "compress.py")
          + "  (KVH_ASSETS must point at 758's assets.pt)")


if __name__ == "__main__":
    main()
