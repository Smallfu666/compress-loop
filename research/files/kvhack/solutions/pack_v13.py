"""Inline v13 and its local tCoder without modifying the shared packer."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.pack_v10 import bake, drop_unused, inline_codec, sha256


def main(root, outdir, keep, step_k, step_v):
    root = Path(root)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    source = (root / 'solutions/v13.py').read_text()
    before, local = source.split('            # Begin local symbol dump\n')
    _, after = local.split('            # End local symbol dump\n')
    source = before + after
    codec = (root / 'solutions/tcoder.py').read_text()
    text, used = bake(source, {'KVH_KEEP': str(keep), 'KVH_STEP_K': str(step_k), 'KVH_STEP_V': str(step_v)})
    text = inline_codec(text, codec)
    text = drop_unused(text)
    assert 'os.environ' not in text and 'sys.path' not in text
    out = outdir / 'compress.py'
    out.write_text(text)
    print(f'wrote {out} sha256={sha256(str(out))}; baked={sorted(used)}')
    return out


if __name__ == '__main__':
    main(Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / 'out' / 'r1a',
         keep=0.20, step_k=1.6, step_v=1.5)
