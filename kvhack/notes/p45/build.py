"""Pin the previously scored KV² candidate and derive a phrase-isolated variant."""
import hashlib
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from notes.p29.screen import BASE, ASSET


def replace(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def make_phrase(wrapper):
    lo = wrapper.index("            selected = proxy.topk")
    hi = wrapper.index("            visited = set()", lo)
    wrapper = wrapper[:lo] + """            count = max(1, int((hi-lo)*self.keep))
            selected, positions, mask = _phrases(proxy, count, lo, n, kv[0][0].dtype)
            anchors = ids.index_select(1, selected)
            cache = DynamicCache()
            for layer, (k, v) in enumerate(kv):
                cache.update(k, v, layer)
""" + wrapper[hi:]
    wrapper = replace(wrapper, "            # _replay_max includes causal probes in the denominator. Only",
                      "            # The local denominator excludes tokens from other cues. Only")
    wrapper = replace(wrapper, '_replay_max(attn, kwargs["hidden_states"], kwargs["position_embeddings"], local, False)',
                      '_cue_max(attn, kwargs["hidden_states"], kwargs["position_embeddings"], local, mask)')
    wrapper = replace(wrapper, "input_ids=anchors, position_ids=positions, past_key_values=cache, use_cache=True",
                      "input_ids=anchors, position_ids=positions, attention_mask=mask, past_key_values=cache, use_cache=True")
    return Path(__file__).with_name("cues.py.in").read_text() + wrapper


source = Path("control")
raw = (source / "compress.py").read_bytes()
assert hashlib.sha256(raw).hexdigest() == BASE
assert hashlib.sha256((source / "assets.pt").read_bytes()).hexdigest() == ASSET
text = replace(raw.decode(), "class KVCompressor:", "class _Archive:")
text = replace(text, "TAIL = int('128')", "TAIL = 16")
base = (Path(__file__).resolve().parents[1] / "p43/selector.py.in").read_text()
for mode, wrapper in (("selective", base), ("phrase", make_phrase(base))):
    code = text + replace(wrapper, "@MODE@", mode)
    compile(code, "compress.py", "exec")
    assert len(code.encode()) < 1 << 20
    digest = hashlib.sha256(code.encode()).hexdigest()
    if mode == "selective":
        assert digest == "68e5834e6e6af12864612d90f57fdbc6e3b900e524f7ff1a6ba96ea9623ecc4a"
    dst = Path(mode)
    dst.mkdir()
    (dst / "compress.py").write_text(code)
    shutil.copyfile(source / "assets.pt", dst / "assets.pt")
    print(mode, len(code.encode()), digest)
