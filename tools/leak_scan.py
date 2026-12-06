"""Fail if a tracked or staged file holds a secret, a cluster identity or a personal path."""
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
PATTERNS = {
    "token": r"\b(hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|sk-[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16})",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY",
    "personal path": r"/(home|work|Users)/(?!\$|<|\{)[A-Za-z0-9_.-]+",
    "ip address": r"\b(?!127\.|0\.)(?:\d{1,3}\.){3}\d{1,3}\b",
}


def local_identity():
    """Your own account string, read from your private config so that it never has to be written here."""
    conf = pathlib.Path.home() / ".config/compress-loop/nano4.env"
    if conf.exists():
        m = re.search(r"^NANO4_ACCOUNT=['\"]?([^\s'\"#]+)", conf.read_text(), re.M)
        if m:
            PATTERNS["nano4 account"] = re.escape(m.group(1))


def main():
    local_identity()
    files = subprocess.run(["git", "ls-files", "-z", "--cached"], cwd=ROOT, capture_output=True, text=True, check=True)
    bad = 0
    for name in filter(None, files.stdout.split("\0")):
        blob = subprocess.run(["git", "show", f":{name}"], cwd=ROOT, capture_output=True).stdout
        if len(blob) > 2_000_000:
            print(f"{name}: {len(blob)} bytes; files above 2 MB do not belong in git")
            bad += 1
        for i, line in enumerate(blob.decode("utf-8", "replace").splitlines(), 1):
            for kind, pat in PATTERNS.items():
                if re.search(pat, line):
                    print(f"{name}:{i}: {kind}")
                    bad += 1
    print("leak scan: " + (f"{bad} problem(s)" if bad else "clean"))
    sys.exit(bool(bad))


main()
