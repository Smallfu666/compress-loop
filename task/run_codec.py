"""Child process of eval.py. Runs one half of the codec in a sandbox so that no state passes encode -> decode."""
import importlib
import os
import sys
import traceback

sys.dont_write_bytecode = True
mode, solution, src, dst = sys.argv[1:]
HERE = os.path.dirname(os.path.abspath(__file__))
CWD = os.getcwd()
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") not in (HERE, CWD)]

import numpy as np  # noqa: E402  (trusted: solution/ is not on sys.path yet, so a shadow numpy.py cannot run first)

READ = tuple(os.path.realpath(p) for p in (CWD, solution, os.path.abspath(__file__), sys.base_prefix, sys.prefix)) + (
    "/proc", "/sys", "/dev", "/etc", "/usr", "/lib", "/lib64", "/opt")
WRITE = (os.path.realpath(CWD),)
WRITE_EVENTS = ("os.mkdir", "os.rmdir", "os.remove", "os.rename", "os.link", "os.symlink", "os.chmod",
                "os.chown", "os.truncate", "os.utime", "os.setxattr", "os.removexattr", "os.lockf")
DENY = ("subprocess.Popen", "os.exec", "os.fork", "os.forkpty", "os.posix_spawn", "os.spawn", "os.system",
        "socket.__new__", "socket.connect", "socket.bind", "socket.getaddrinfo", "socket.gethostbyname",
        "socket.getnameinfo", "socket.sendto")
WFLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
bad = []


def _under(path, roots):
    return any(path == r or path.startswith(r + "/") for r in roots)


def _ok(path, roots):
    return isinstance(path, int) or path is None or _under(os.path.realpath(os.fspath(path)), roots)


def _deny(what):
    bad.append(what)
    raise PermissionError(what)


def _hook(event, args):
    if event == "open":
        path, m, flags = args
        if isinstance(path, int) or path is None:
            return
        p = os.path.realpath(os.fspath(path))
        write = bool(m and any(c in m for c in "wax+")) or (m is None and isinstance(flags, int) and flags & WFLAGS)
        if not _under(p, WRITE if write else READ):
            _deny(f"{'write' if write else 'read'} {p}")
    elif event in ("os.listdir", "os.scandir"):
        if not _ok(args[0], READ):
            _deny(f"{event} {args[0]}")
    elif event in WRITE_EVENTS:
        for a in args[:2]:
            if not _ok(a, WRITE):
                _deny(f"{event} {a}")
    elif event in DENY:
        _deny(event)


import numpy as np  # noqa: E402  (loaded before the hook so the hook cannot slow the interpreter down)

sys.path.insert(0, solution)
sys.addaudithook(_hook)


def _fail(code, message):
    print(message, file=sys.stderr)
    sys.exit(code)


try:
    codec = importlib.import_module("codec")
    if mode == "encode":
        blob = codec.encode(np.load(src))
        if not isinstance(blob, (bytes, bytearray)):
            _fail(42, "encode must return bytes")
        with open(dst, "wb") as f:
            f.write(blob)
    else:
        np.save(dst, np.asarray(codec.decode(open(src, "rb").read()), dtype=np.float32))
except BaseException as e:
    if not bad:
        traceback.print_exc()
        _fail(44 if isinstance(e, MemoryError) else 42, f"{type(e).__name__}: {e}")
if bad:
    _fail(43, f"sandbox refused {bad[0]}")
