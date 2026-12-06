#!/usr/bin/env python3
"""Comment-free token stream of a C / C++ / CUDA source file.

Gate T (PORT_PR_CAMPAIGN_V2.md section 5) compares two versions of a file by this
stream: equal streams mean the files differ only in comments and whitespace,
which is what a comment cleanup or an uncrustify pass may change.

String and character literals are kept whole (their inner whitespace counts).
Preprocessor lines are tokenised like code, with a NEWLINE marker at the end of
each directive, because a line break ends a directive and so is not just layout.
Backslash-newline continuations are joined first, as the compiler does.

Usage:
  ctokens.py FILE                 print one token per line
  ctokens.py --cmp OLD NEW        exit 0 if the streams are equal, 1 if not
                                  (prints the first difference with context)
"""
import re
import sys

TOKEN = re.compile(r"""
    (?P<ws>[ \t\f\v\r]+)
  | (?P<nl>\n)
  | (?P<lc>//[^\n]*)
  | (?P<bc>/\*.*?\*/)
  | (?P<str>(?:u8|u|U|L)?"(?:\\.|[^"\\\n])*")
  | (?P<raw>R"(?P<d>[^()\\ ]{0,16})\(.*?\)(?P=d)")
  | (?P<chr>(?:u8|u|U|L)?'(?:\\.|[^'\\\n])*')
  | (?P<num>\.?[0-9](?:[eEpP][+-]|[0-9A-Za-z_.'])*)
  | (?P<id>[A-Za-z_][A-Za-z_0-9]*)
  | (?P<op>>>=|<<=|\.\.\.|->\*|<=>|::|->|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%&|^]=|\#\#|[][(){};:,.?~!%^&*+=<>|/#-])
  | (?P<bad>.)
""", re.S | re.X)


def tokens(text):
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\\\n", "", text)            # line splicing happens before tokenising
    out = []
    in_pp = False                                # inside a preprocessor directive
    at_line_start = True
    for m in TOKEN.finditer(text):
        kind = m.lastgroup
        if kind in ("ws", "lc"):
            continue
        if kind == "bc":                         # even one spanning lines: it does not end a directive
            continue
        if kind == "nl":
            if in_pp:
                out.append("<PP-END>")
                in_pp = False
            at_line_start = True
            continue
        tok = m.group()
        if kind == "op" and tok == "#" and at_line_start:
            in_pp = True
        if kind == "bad":
            raise SystemExit("ctokens: cannot tokenise %r at offset %d" % (tok, m.start()))
        out.append(tok)
        at_line_start = False
    if in_pp:
        out.append("<PP-END>")
    return out


def main(argv):
    if len(argv) == 2:
        sys.stdout.write("\n".join(tokens(open(argv[1], encoding="utf-8", errors="surrogateescape").read())) + "\n")
        return 0
    if len(argv) == 4 and argv[1] == "--cmp":
        a = tokens(open(argv[2], encoding="utf-8", errors="surrogateescape").read())
        b = tokens(open(argv[3], encoding="utf-8", errors="surrogateescape").read())
        if a == b:
            print("TOKENS EQUAL (%d tokens): %s == %s" % (len(a), argv[2], argv[3]))
            return 0
        i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
        print("TOKENS DIFFER at token %d (%d vs %d tokens)" % (i, len(a), len(b)))
        print("  old: %s" % " ".join(a[max(0, i - 8):i + 8]))
        print("  new: %s" % " ".join(b[max(0, i - 8):i + 8]))
        return 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
