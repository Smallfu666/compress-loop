"""f8_pack: build a candidate on #758's own source, with F2's note mechanism as the only addition.

The official board has two keep .20 codecs whose decoded caches are bit-identical locally and which differ by 7.4 P
there (#758 = 97.82, an independently packed control = 90.43), so a candidate may not be packed from a fresh
`v10.py`: it has to be #758's c29_pass3 source, rebuilt from commit 43574eba6f36 exactly as
`out/k19_758/rebuild19.py` does it (sha 2b3e83b3553c...), plus our addition and nothing else.

The addition is `f2-notes`' mechanism (kvhack/solutions/f2_notes.py in the F2 worktree): compress() lets the model
write N note tokens, and their KV rows are re-rotated onto slots immediately before the always-kept tail.  That file
is read, never written: the note-generation methods are lifted out of it by name at build time, so a change F2 makes
(eos stop, batched streams) arrives here without editing their branch.

What the patch does to #758's source, in full:
    + import sys
    + one line at the end of __init__:  self._notes_init(model, tokenizer)
    + two def lines renamed: _select -> _select_plain, compress -> _compress_plain
    + the block appended at the end of the class: _notes_init, _note_rows, _with_notes, _select, compress
Nothing else.  With KVH_NOTES=0 the new compress() returns _compress_plain() on the untouched cache and _select()
delegates with no window, so the object is #758's -- that is the negative control (notes/f8_control.py).
"""
import ast
import hashlib
import os
import subprocess
import sys

C29 = "43574eba6f36"
SOURCE_758 = "2b3e83b3553c8ba5e1f1d00f39c885fa5b840e909df4298da06793a14856b5a6"
ASSETS_758 = "190b6691ecfc2d148e86839a6c20dea3e2828d3f422a9ff3a0264593b448c0a8"
ASSETS_758_BYTES = 100763271
C29_SETTINGS = dict(KVH_CTX_BUCKETS="16", KVH_CTX_PASSES="3", KVH_CTX_SCALE_BUCKETS="1",
                    KVH_CTX_TABLES="archive", KVH_PACK2="1", KVH_PRED="ctx", KVH_SCORE="kvzap",
                    KVH_STEP_K="1.6", KVH_STEP_V="1.5", KVH_TAIL="128", KVH_TAILSTEP="0.5")
MUST = dict(KVH_TAILSTEP="0.5", KVH_STEP_K="1.6", KVH_STEP_V="1.5", KVH_TAIL="128", KVH_SCORE="kvzap",
            KVH_PRED="ctx", KVH_CTX_TABLES="archive", KVH_PACK2="1", KVH_CTX_BUCKETS="16",
            KVH_CTX_SCALE_BUCKETS="1", KVH_CTX_PASSES="3")
# keep as a function of the prefilled length, bit-for-bit F10's `keep_at` (f10_lenkeep.py): knots at 4096, 8192 and
# 16384 tokens, piecewise LINEAR IN n (not in log n), held at the end values, and the same order of operations so the
# float -- and therefore int(round(keep * total)) -- is the same number.
KEEP_AT = '''    def _keep_at(self, n):
        a, b, c = self.keep_rule          # keep at 4096, 8192 and 16384 tokens; linear in n, held at the ends
        if n <= 4096: return a
        if n >= 16384: return c
        return a + (b - a) * (n - 4096) / (8192 - 4096) if n <= 8192 else b + (c - b) * (n - 8192) / (16384 - 8192)

'''
RENAMES = (("    def _select(self, S, nsink, nbody, ntail):", "    def _select_plain(self, S, nsink, nbody, ntail):"),
           ("    def compress(self, kv, queries, info):", "    def _compress_plain(self, kv, queries, info):"))
REWRITE = (("super()._select(", "self._select_plain("), ("super().compress(", "self._compress_plain("),
           ("v10.rope_cos_sin(", "rope_cos_sin("), ("v10.rope(", "rope("),
           ("v10.TAIL", "TAIL"), ("v10.SINK", "SINK"), ("DynamicCache()", "_dynamic_cache()"))

HELPERS = '''

def _dynamic_cache():
    """transformers.DynamicCache without a module-level transformers import: the judge has already imported it."""
    cls = getattr(sys.modules.get("transformers"), "DynamicCache", None)
    if cls is None:
        from transformers import DynamicCache as cls
    return cls()
'''


def sha(text):
    return hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest()


def c29_sources(worktree, tmp):
    """The c29 tree rebuild19.py rebuilds from: pack_v10.py, v10.py, tcoder.py at commit 43574eba6f36."""
    d = os.path.join(tmp, "c29src")
    for rel in ("tools/pack_v10.py", "solutions/v10.py", "solutions/tcoder.py"):
        p = os.path.join(d, rel)
        if not os.path.exists(p):
            os.makedirs(os.path.dirname(p), exist_ok=True)
            blob = subprocess.run(["git", "-C", worktree, "show", f"{C29}:kvhack/{rel}"],
                                  capture_output=True, check=True).stdout
            open(p, "wb").write(blob)
    return d


def packer(ctx_dir):
    ctx = {"__file__": "pack_v10.py", "__name__": "packer"}
    exec(compile(open(os.path.join(ctx_dir, "tools", "pack_v10.py")).read(), "pack_v10.py", "exec"), ctx)
    return ctx


def base_758(ctx_dir):
    """#758's source before baking: v10.py at c29 minus the local symbol dump, which the packer re-emits."""
    src = open(os.path.join(ctx_dir, "solutions", "v10.py")).read()
    before, local = src.split("            # Begin local symbol dump\n")
    _, after = local.split("            # End local symbol dump\n")
    return before + after


def f2_block(f2_path):
    """Lift F2's mechanism out of their file by name; the file is read only."""
    src = open(f2_path).read()
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)

    def text(node):
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])]) - 1
        return "".join(lines[start:node.end_lineno])

    mod = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("INSTRUCTS", "PERIODS"):
            mod[node.targets[0].id] = text(node)
        elif isinstance(node, ast.FunctionDef) and node.name == "cut_cycle":
            mod["cut_cycle"] = text(node)
    methods = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "KVCompressor":
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name in ("_note_rows", "_with_notes", "_select",
                                                                    "compress", "__init__"):
                    methods[sub.name] = text(sub)
    missing = [k for k in ("INSTRUCTS", "PERIODS", "cut_cycle") if k not in mod] + \
              [k for k in ("_note_rows", "_with_notes", "_select", "compress") if k not in methods]
    if missing:
        raise SystemExit(f"{f2_path} no longer has {missing}; the patch needs them")
    body = "".join(mod[k] for k in ("INSTRUCTS", "PERIODS", "cut_cycle"))
    init = methods["__init__"]
    # F2's __init__ does super().__init__ then the note state; here the state becomes _notes_init, called from the
    # patched __init__, so #758's own __init__ keeps its text.
    state = [ln for ln in init.splitlines(keepends=True)
             if ln.strip() and "super().__init__" not in ln and ln.startswith("        ")]
    notes_init = ("    def _notes_init(self, model, tokenizer):\n"
                  "        self.model, self.tok = model, tokenizer\n" + "".join(state))
    tail = "".join(methods[k] for k in ("_note_rows", "_with_notes", "_select", "compress"))
    return body, notes_init, tail


def canon_rule(rule):
    """'0.2,0.18,0.14' -> '(0.2, 0.18, 0.14)': the literal baked into the candidate."""
    if not rule:
        return None
    xs = [canon(x) for x in str(rule).split(",")]
    if len(xs) != 3:
        raise SystemExit(f"--keep-rule needs three values (4k,8k,16k), got {rule!r}")
    return "(" + ", ".join(xs) + ")"


def patch(text, f2_path=None, keep_rule=None):
    """Apply the patch to #758's source; returns (patched text, block text, the block's line count).

    keep_rule is the baked literal '(a, b, c)' or None.  With it, exactly two lines of #758's own code change --
    the keep literal gains a rule tuple, and _select's budget line reads the rule at this n -- plus the _keep_at
    method appended to the class.  With no notes there is no other change at all.
    """
    block = ""
    if keep_rule:
        anchor = "        self.keep = float("
        i = text.index(anchor)
        j = text.index("\n", i) + 1
        text = text[:j] + f"        self.keep_rule = {keep_rule}\n" + text[j:]
        old = "        m = min(total, max(int(round(self.keep * total)), "
        if old not in text:
            raise SystemExit("anchor missing: the one line that turns keep into a slot count")
        text = text.replace(old, "        m = min(total, max(int(round(self._keep_at(nbody + nsink) * total)), ", 1)
        text = text.rstrip("\n") + "\n\n" + KEEP_AT.rstrip("\n") + "\n"
        block = KEEP_AT
    if not f2_path:
        return text, block, len(block.splitlines())
    for old, new in RENAMES:
        if old not in text:
            raise SystemExit(f"anchor missing from #758's source: {old!r}")
        text = text.replace(old, new, 1)
    if "\nimport zlib\n" not in text:
        raise SystemExit("anchor missing: import zlib")
    text = text.replace("\nimport zlib\n", "\nimport zlib\nimport sys\n", 1)
    anchor = "        self.seen = {}"
    if anchor not in text:
        raise SystemExit("anchor missing: self.seen = {} at the end of __init__")
    i = text.index(anchor)
    j = text.index("\n", i) + 1
    text = text[:j] + "        self._notes_init(model, tokenizer)\n" + text[j:]
    body, notes_init, tail = f2_block(f2_path)
    module_level = body + HELPERS          # INSTRUCTS, PERIODS, cut_cycle, _dynamic_cache: column 0, before the class
    methods = "\n" + notes_init + "\n" + tail
    for old, new in REWRITE:
        module_level = module_level.replace(old, new)
        methods = methods.replace(old, new)
    # module-level helpers must not sit after the class: an indented def under a module-level def is a nested
    # function, which loads fine and silently loses every method. Insert them before the class instead.
    anchor = "\nclass KVCompressor:"
    if anchor not in text:
        raise SystemExit("anchor missing: class KVCompressor")
    no_block = text
    text = text.replace(anchor, "\n" + module_level.rstrip("\n") + "\n" + anchor, 1)
    if not text.rstrip().endswith("\n"):
        text += "\n"
    # the class is the last statement in the file, so appending at four spaces keeps these methods inside it
    text = text + methods
    return text, block + module_level + "\n" + methods, len((block + module_level + "\n" + methods).splitlines())


def build(worktree, tmp, keep, notes, streams, f2_path=None, f2_commit="", assets=None, keep_rule=None):
    """Return (compress.py text, info dict).  keep is the KVH_KEEP literal, notes the KVH_NOTES literal."""
    ctx_dir = c29_sources(worktree, tmp)
    ctx = packer(ctx_dir)
    if notes and keep_rule:
        raise SystemExit("keep-rule and notes are not wired together: F2's _select override reads self.keep and "
                         "would bypass the rule")
    rule = canon_rule(keep_rule) if keep_rule else None
    patched, block_text, block_lines = patch(base_758(ctx_dir), f2_path if notes else None, rule)
    settings = dict(MUST, KVH_KEEP=canon(keep))
    if notes:  # the note block is the only thing that reads these
        settings.update(KVH_NOTES=str(int(notes)), KVH_STREAMS=str(int(streams)))
    baked, used = ctx["bake"](patched, settings)
    text = ctx["drop_unused"](ctx["inline_codec"](baked, open(os.path.join(ctx_dir, "solutions",
                                                                       "tcoder.py")).read()))
    if "os.environ" in text or "import tcoder" in text or "tcoder.encode" in text:
        raise SystemExit("the build left an env lookup or a tcoder reference in compress.py")
    info = dict(keep=canon(keep), keep_rule=rule, notes=int(notes), streams=int(streams), baked=sorted(used),
                block_text=block_text, block_lines=len(block_text.splitlines()),
                sha256=sha(text), bytes=len(text.encode()),
                f2_path=f2_path, f2_commit=f2_commit, c29=C29, source_758=SOURCE_758)
    return text, info


def canon(keep):
    """One spelling per keep, so a candidate at .20 differs from #758 only by the patch and not by '0.2' vs '.20'."""
    try:
        return f"{float(keep):g}"
    except ValueError:
        raise SystemExit(f"not a keep fraction: {keep!r}")


def diff_lines(a, b):
    """Added + removed lines between two sources (what the brief asks the build to print)."""
    import difflib
    d = list(difflib.unified_diff(a.splitlines(), b.splitlines(), "758.py", "candidate.py", n=0, lineterm=""))
    return sum(1 for ln in d if ln[:1] in "+-" and not ln.startswith(("+++", "---"))), d


def write_candidate(out_dir, text, info, assets=None, sums=True):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "compress.py")
    open(p, "w").write(text)
    rows = [("compress.py", info["sha256"])]
    if assets:
        import shutil
        q = os.path.join(out_dir, "assets.pt")
        if os.path.abspath(assets) != os.path.abspath(q):
            shutil.copyfile(assets, q)
        got, n = hashlib.sha256(open(q, "rb").read()).hexdigest(), os.path.getsize(q)
        rows.append(("assets.pt", got))
        info.update(assets_sha256=got, assets_bytes=n, assets_matches_758=(got == ASSETS_758))
        if got != ASSETS_758:
            info["assets_warning"] = f"assets.pt is {got[:16]}..., not #758's {ASSETS_758[:16]}..."
    if sums:
        open(os.path.join(out_dir, "SHA256SUMS"), "w").write(
            "".join(f"{h}  {n}\n" for n, h in rows))
    return p
