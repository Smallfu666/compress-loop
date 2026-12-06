"""Child process of eval.py. Runs one half of the codec so that no state passes from encode to decode."""
import importlib
import sys

import numpy as np

mode, solution, src, dst = sys.argv[1:]
sys.dont_write_bytecode = True
sys.path.insert(0, solution)
codec = importlib.import_module("codec")
if mode == "encode":
    blob = codec.encode(np.load(src))
    if not isinstance(blob, (bytes, bytearray)):
        sys.exit("encode must return bytes")
    open(dst, "wb").write(blob)
else:
    np.save(dst, np.asarray(codec.decode(open(src, "rb").read()), dtype=np.float32))
