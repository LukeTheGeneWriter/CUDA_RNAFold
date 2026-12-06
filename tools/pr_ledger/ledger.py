#!/usr/bin/env python3
"""PR ledger: what a branch adds to upstream, counted honestly.

For BASE..HEAD (git refs), per file and in total:
  code+      added lines that hold code (a trailing comment still counts as code)
  cmt+       added comment-only lines
  blank+     added blank lines
  del        removed lines (any kind)
  narr       added comment lines in blocks that carry history / measurement / people
             (heuristic marker list below; a scale estimate, reviewed by eye)
  //         added C++-style comment lines (upstream: C-style comments only)
  getenv     added getenv( calls (upstream asks for env vars to be kept minimal)
  names      added lines naming a person outside a file-header credit

Usage: ledger.py [--repo DIR] [--md] BASE HEAD [-- PATHSPEC...]
Exit 0 always; it reports, it does not judge.
"""
import collections
import re
import subprocess
import sys

NARR = re.compile(
    r"(20\d\d-\d\d|\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w* 20\d\d|measured|A100|laptop|RTX|"
    r"\bncu\b|nsys|\b[0-9a-f]{8}\b|PORT_[A-Z_0-9]+|Luke|Langdon|Bill\b|Ronny|was (hard|previously)|used to\b|"
    r"\d+(\.\d+)? ?%|\d+(\.\d+)? ?(ms|µs|us)\b|negctl|NEGCTL|campaign|session|\bS\d\b|\bP\d[a-d]?\b|\bN\d[a-z]?\b|"
    r"\bH\d\b|\bQ\d\b)", re.I)
NAMES = re.compile(r"\b(Luke|Langdon|Bill|Ronny|WBL|Claude)\b")
C_LIKE = re.compile(r"\.(c|h|cu|cuh|inc|cpp|hpp|i|ts)$")
HASH_LIKE = re.compile(r"(\.(m4|ac|am|in|sh|py|mk)$|Makefile)")


def git(repo, *args):
    return subprocess.run(["git", "-C", repo] + list(args), capture_output=True, text=True,
                          errors="surrogateescape", check=True).stdout


def ledger(repo, base, head, paths):
    diff = git(repo, "diff", "-U0", "--no-color", "--no-renames", base, head, "--", *paths)
    files = collections.OrderedDict()
    cur = None
    inblock = False
    block = []

    def st():
        return files.setdefault(cur, collections.Counter())

    def flush():
        nonlocal block
        if block and cur:
            if any(NARR.search(x) for x in block):
                st()["narr"] += len(block)
        block = []

    for ln in diff.splitlines():
        if ln.startswith("diff --git"):
            flush(); cur = None; inblock = False
            continue
        if ln.startswith("+++ "):
            cur = ln[6:] if ln.startswith("+++ b/") else None
            if cur: st()
            continue
        if ln.startswith("--- ") or ln.startswith("@@"):
            flush(); inblock = False
            continue
        if cur is None:
            continue
        if ln.startswith("-"):
            st()["del"] += 1
            continue
        if not ln.startswith("+"):
            continue
        s = ln[1:].strip()
        c = st()
        if not s:
            c["blank+"] += 1
            continue
        if "getenv(" in s:
            c["getenv"] += 1
        if NAMES.search(s):
            c["names"] += 1
        is_cmt = False
        if C_LIKE.search(cur):
            if inblock:
                is_cmt = True
                if "*/" in s:
                    inblock = False
                    if s.split("*/", 1)[1].strip():
                        is_cmt = False
            elif s.startswith("//"):
                is_cmt = True
                c["//"] += 1
            elif s.startswith("/*"):
                is_cmt = "*/" not in s or not s.split("*/", 1)[1].strip()
                inblock = "*/" not in s
            else:
                if "//" in s and not re.search(r'"[^"]*//', s):
                    c["//"] += 1
                if "/*" in s and "*/" not in s.split("/*", 1)[1]:
                    inblock = True
        elif HASH_LIKE.search(cur):
            is_cmt = s.startswith("#") or s.startswith("dnl")
        if is_cmt:
            c["cmt+"] += 1
            block.append(s)
        else:
            c["code+"] += 1
            flush()
    flush()
    return files


COLS = ["code+", "cmt+", "blank+", "del", "narr", "//", "getenv", "names"]


def main(argv):
    repo = "."
    md = False
    args = argv[1:]
    while args and args[0].startswith("--") and args[0] != "--":
        if args[0] == "--repo":
            repo = args[1]; args = args[2:]
        elif args[0] == "--md":
            md = True; args = args[1:]
        else:
            print(__doc__); return 2
    if len(args) < 2:
        print(__doc__); return 2
    base, head = args[0], args[1]
    paths = args[3:] if len(args) > 2 and args[2] == "--" else []
    files = ledger(repo, base, head, paths)
    tot = collections.Counter()
    for c in files.values():
        tot.update(c)
    w = max([len(f) for f in files] + [5])
    if md:
        print("| file | " + " | ".join(COLS) + " |")
        print("|---|" + "---:|" * len(COLS))
        for f, c in files.items():
            print("| `%s` | " % f + " | ".join(str(c[k]) for k in COLS) + " |")
        print("| **total** | " + " | ".join("**%d**" % tot[k] for k in COLS) + " |")
    else:
        print("%-*s " % (w, "file") + " ".join("%7s" % k for k in COLS))
        for f, c in files.items():
            print("%-*s " % (w, f) + " ".join("%7d" % c[k] for k in COLS))
        print("%-*s " % (w, "TOTAL") + " ".join("%7d" % tot[k] for k in COLS))
    cm = tot["code+"] + tot["cmt+"]
    print("\n%s..%s: %d files, +%d lines (%d code, %d comment = %.1f %% of non-blank, %d blank), -%d; "
          "narrative %d, // %d, getenv %d, names %d"
          % (base, head, len(files), tot["code+"] + tot["cmt+"] + tot["blank+"], tot["code+"], tot["cmt+"],
             100.0 * tot["cmt+"] / max(1, cm), tot["blank+"], tot["del"], tot["narr"], tot["//"], tot["getenv"],
             tot["names"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
