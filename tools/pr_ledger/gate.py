#!/usr/bin/env python3
"""Gates for a PR branch, run before it is shown to anyone.

  gate.py [--repo DIR] tokens  SRC_REF PR_REF PATH[=SRCPATH] ...
      Gate T. For each file, the PR's version and the source's version (default: same path)
      must have equal comment-free token streams after BOTH are put through upstream's
      uncrustify config (deterministic, so the brace removals it makes apply to both).
      Equal = the PR changed only comments, whitespace and layout. Any other difference
      is printed and must be listed in the PR's ledger as intended.

  gate.py [--repo DIR] style   BASE_REF PR_REF PATH ...
      Upstream's formatting on OUR lines only. Runs uncrustify on the PR's file and reports
      lines that uncrustify would change AND that the PR added or changed relative to BASE.
      Upstream's own lines are never touched (CONTRIBUTING.md: no cosmetic commits).
      New files are checked whole.

The uncrustify config always comes from BASE/SRC's misc/uncrustify.cfg at v2.8.0.
Exit status: 0 all clean, 1 something to look at.
"""
import difflib
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ctokens import tokens  # noqa: E402

CFG_REF = "v2.8.0:misc/uncrustify.cfg"
MAX_HUNKS = int(os.environ.get("GATE_MAX_HUNKS", "12"))  # 0 = no limit
C_LIKE = re.compile(r"\.(c|h|cu|cuh|inc|cpp|hpp)$")


def git(repo, *args, check=True):
    p = subprocess.run(["git", "-C", repo] + list(args), capture_output=True, text=True,
                       errors="surrogateescape")
    if check and p.returncode:
        raise SystemExit("git %s: %s" % (" ".join(args), p.stderr.strip()))
    return p


def blob(repo, ref, path):
    p = git(repo, "show", "%s:%s" % (ref, path), check=False)
    return p.stdout if p.returncode == 0 else None


class Uncrustify:
    def __init__(self, repo):
        self.dir = tempfile.mkdtemp(prefix="gate_")
        self.cfg = os.path.join(self.dir, "u.cfg")
        open(self.cfg, "w").write(git(repo, "show", CFG_REF).stdout)

    def run(self, text, path):
        lang = "CPP" if path.endswith((".cu", ".cuh", ".cpp", ".hpp")) else "C"
        src = os.path.join(self.dir, "in" + os.path.splitext(path)[1])
        open(src, "w", errors="surrogateescape").write(text)
        p = subprocess.run(["uncrustify", "-q", "-l", lang, "-c", self.cfg, "-f", src],
                           capture_output=True, text=True, errors="surrogateescape")
        if p.returncode:
            raise SystemExit("uncrustify failed on %s: %s" % (path, p.stderr.strip()[:300]))
        return p.stdout


def gate_tokens(repo, src_ref, pr_ref, specs):
    u = Uncrustify(repo)
    bad = 0
    for spec in specs:
        path, _, srcpath = spec.partition("=")
        srcpath = srcpath or path
        a, b = blob(repo, src_ref, srcpath), blob(repo, pr_ref, path)
        if a is None or b is None:
            print("MISSING  %s (src %s, pr %s)" % (path, a is not None, b is not None)); bad += 1; continue
        if not C_LIKE.search(path):
            same = a == b
            print("%s  %s (not C: byte compare)" % ("EQUAL   " if same else "DIFFERS ", path)); bad += not same
            continue
        ta, tb = tokens(u.run(a, srcpath)), tokens(u.run(b, path))
        if ta == tb:
            print("EQUAL    %s  (%d tokens)" % (path, len(ta)))
            continue
        bad += 1
        print("DIFFERS  %s  (%d vs %d tokens)" % (path, len(ta), len(tb)))
        sm = difflib.SequenceMatcher(None, ta, tb, autojunk=False)
        shown = 0
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op == "equal":
                continue
            print("   %-7s src[%d:%d] %s\n           pr [%d:%d] %s"
                  % (op, i1, i2, " ".join(ta[i1:i2])[:160], j1, j2, " ".join(tb[j1:j2])[:160]))
            shown += 1
            if MAX_HUNKS and shown >= MAX_HUNKS:
                print("   ..."); break
    return bad


def our_lines(repo, base, pr, path):
    """Line numbers (1-based, in the PR's file) that PR added or changed relative to BASE; None = new file."""
    if blob(repo, base, path) is None:
        return None
    d = git(repo, "diff", "-U0", "--no-color", base, pr, "--", path).stdout
    lines = set()
    for m in re.finditer(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", d, re.M):
        start, n = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
        lines.update(range(start, start + n))
    return lines


def gate_style(repo, base, pr, paths):
    u = Uncrustify(repo)
    bad = 0
    for path in paths:
        if not C_LIKE.search(path):
            continue
        text = blob(repo, pr, path)
        if text is None:
            print("MISSING  %s" % path); bad += 1; continue
        ours = our_lines(repo, base, pr, path)
        fmt = u.run(text, path)
        a, b = text.splitlines(), fmt.splitlines()
        flagged = []
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if op == "equal":
                continue
            rng = range(i1 + 1, max(i2, i1 + 1) + 1)
            if ours is None or any(k in ours for k in rng):
                flagged.append((i1 + 1, a[i1:i2], b[j1:j2]))
        if not flagged:
            print("CLEAN    %s%s" % (path, " (new file, whole file)" if ours is None else " (our %d lines)" % len(ours)))
            continue
        bad += 1
        print("RESTYLE  %s: %d places on our lines" % (path, len(flagged)))
        for ln, old, new in flagged[:8]:
            print("   line %d\n     have: %s\n     want: %s" % (ln, " | ".join(old)[:150], " | ".join(new)[:150]))
        if len(flagged) > 8:
            print("   ...")
    return bad


def main(argv):
    repo = "."
    args = argv[1:]
    if args[:1] == ["--repo"]:
        repo, args = args[1], args[2:]
    if len(args) < 4 or args[0] not in ("tokens", "style"):
        print(__doc__); return 2
    fn = gate_tokens if args[0] == "tokens" else gate_style
    bad = fn(repo, args[1], args[2], args[3:])
    print("\n%s: %s" % (args[0], "ALL CLEAN" if not bad else "%d file(s) to look at" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
