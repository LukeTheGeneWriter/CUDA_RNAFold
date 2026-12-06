# Upstream PR checklist (ViennaRNA `CONTRIBUTING.md`, v2.8.0)

Every PR draft in `docs/pr/<id>.md` copies this list and ticks each item with evidence. These are upstream's rules
("otherwise your pull request can't be considered"); the ones marked **(ours)** are this campaign's additions.

## Before any PR
- [ ] Changes discussed with the core developers first (issue, email, or in person)
- [ ] Contributor License Agreement agreed by every author of the PR's commits

## The branch
- [ ] Cut from `upstream/user-contrib`; the PR targets **`user-contrib`** (PRs to `master` are rejected)
- [ ] Branch `pr/<id>` on the fork (`LukeTheGeneWriter/ViennaRNA`); opened as a **draft**
- [ ] **Atomic commits**: one feature or fix per commit
- [ ] **Descriptive commit messages**
- [ ] **No cosmetic commits**: upstream's own lines are not reformatted or re-spelled
- [ ] **No generated files** checked in (configure, Makefile.in, .o, man pages, notebooks ...)
- [ ] **(ours)** No `Co-Authored-By: Claude` lines on `pr/*` commits

## The code
- [ ] **Formatting** follows `misc/uncrustify.cfg` on our lines: `gate.py style BASE PR <files>` CLEAN
- [ ] **Only necessary symbols exposed**; everything else `static`. Checked with `nm -g` on libRNA
- [ ] **API symbols prefixed `vrna_`**; header macros `VRNA_`
- [ ] **C-style comments** (`/* */`) only; ledger `//` = 0
- [ ] Comments say what the code does and why, in the present tense; **(ours)** narrative = 0 (no dates, measurements,
      devices, commit ids, campaign ids, people); history moved to `docs/design/<module>.md` in CUDA_RNAFold
- [ ] **(ours)** No new environment variables unless argued for individually in the PR text (upstream has none)
- [ ] **(ours)** Gate T: every file taken from LFB_v2.8 is token-equal to it after uncrustify, or each difference is
      listed below as intended

## Tests
- [ ] **Test cases** for the new code, in `tests/` (C library, executables, scripting interfaces as they apply)
- [ ] **`make check`** passes on a clean build of the branch
- [ ] **(ours)** The test fails without the change (negative control), and the CPU-only build is unchanged

## The ledger (paste `ledger.py --md upstream/user-contrib pr/<id>`)
| file | code+ | cmt+ | blank+ | del | narr | // | getenv | names |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

## Intended token differences from LFB_v2.8 (Gate T)
- (none / list each with its reason)
