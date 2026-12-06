# Upstream PR campaign v2: scope (not started)

Status: **all decisions taken 2026-12-06; IN PROGRESS: clean each PR as it is drafted (Luke, 2026-12-06).** Luke's brief: start the PR
campaign from scratch, move all narrative comments out of the code into Markdown, and keep the codebase clean, so that
every PR's line count is a true count of what upstream is asked to review and keep.

Supersedes the 10-29 outline (`PORT_PR_CAMPAIGN.md`, 24 PRs against v2.7.2). That outline stays as a record; nothing in
it is assumed here except the facts re-checked below.

## 1. Where things stand (measured 2026-12-06)

| item | state |
|---|---|
| Upstream | `ViennaRNA/ViennaRNA` master = `user-contrib` = **v2.8.0** (5d2bc728, 2026-11-06); nothing newer |
| Fork | `github.com/LukeTheGeneWriter/ViennaRNA` (remote `fork`): `master` = upstream; one branch `pr/aux-grammar-index` (63ccfab6, Defect A) = **draft PR #303** |
| Source of the port | `origin/LFB_v2.8` 526c147d = v2.8.0 merged into LFB; strict superset of Lukes_Flow_Batching |
| Diff vs v2.8.0 | 297 files, **+65,796 / −113** |

| area | lines added | goes upstream? |
|---|---:|---|
| `src/ViennaRNA/mfe/cuda/` (32 files) | 18,639 | yes, the backend |
| `src/bin/` (gpu_batch.c, RNAfold.c, RNAfold_gpu.h, Makefile.am) | 3,081 | yes |
| other upstream files under `src/ViennaRNA` (Makefile.am 222, mfe.c, global.h, params.c, grammar, dp_matrices, ...) | 769 | yes, the seam |
| build + bindings (m4, interfaces, *.am, *.in) | ~1,300 | yes |
| `tests/` (85 files) | 9,486 | partly (D7, open) |
| `tools/` (64 files) | 8,909 | no (D7, open) |
| `docs/` + root `*.md` (82 files) | 23,559 | no: repo of record |

### Comments: ours against upstream's own code

| | code | code + trailing comment | comment-only | blank | **comment share** | narrative share of comments (heuristic) |
|---|---:|---:|---:|---:|---:|---:|
| **ours**, shipping diff (src, m4, interfaces, build) | 12,100 | 848 | 8,333 | 2,540 | **35.0 %** | **64 %** (~5,300 lines) |
| … `mfe/cuda/` | 9,690 | 782 | 6,275 | 1,892 | 33.7 % | 63 % |
| … `src/bin/` | 1,399 | 64 | 1,217 | 401 | 39.5 % | 74 % |
| … our edits to upstream files | 293 | 0 | 393 | 83 | **51.1 %** | 63 % |
| **upstream v2.8.0**, `src/ViennaRNA/**/*.c` | 104,383 | 1,604 | 11,499 | 23,331 | **8.2 %** | 10 % |
| upstream `mfe/mfe.c` + `loops/` | 3,465 | 19 | 280 | 785 | **6.2 %** | 4 % |
| upstream `src/ViennaRNA/**/*.h` | 45,406 | 697 | 20,580 | 5,036 | 28.7 % (doxygen API docs) | 16 % |

| style point | upstream v2.8.0 | ours |
|---|---|---|
| `//` comment lines in .c | **52** (of 5,345) | **3,154** (of 3,977) |
| `/** … */` doxygen blocks in headers | 1,981 (1,752 `@brief`, 490 `@ingroup`/`@addtogroup`) | 56 (39 `@brief`) |
| `getenv(` in `src/ViennaRNA` + `src/bin` | **0** | **78 call sites, 57 names** |
| source files that name a person | file-header author credits only | 14 files, in running comments |

Exported symbols (`nm -g` on libRNA.a, our WSL build at c28cd54d, an older LFB_v2.8 commit; re-measure at C1) that
stock v2.8.0 doesn't have: **366** = 46 `vrna_*`, 104 C++-mangled, **216 other** (102 `rnafold_*`, 37 `d_*` device
globals, `stage_*`, `fetch_*`, `compute_*`, ...).

## 2. Upstream's own rules (`CONTRIBUTING.md` at v2.8.0). These are hard gates.

1. **PRs go to the `user-contrib` branch.** "Pull requests to the `master` branch will be rejected." → check which
   branch **draft PR #303** targets (the two branches are at the same commit, so the merge ref can't tell us).
2. **Discuss first** (issue, email, or personal contact), and **sign the CLA**, or nothing can be merged.
3. **Atomic commits**, descriptive messages, **no cosmetic commits**, no generated files.
4. **Formatting: `uncrustify -c misc/uncrustify.cfg`.**
5. **Only expose what is necessary**: everything else `static`. Public API prefix `vrna_`, macros `VRNA_`.
6. **C-style comments** (`/* */`), "at any place necessary to make sure your implementation can still be understood".
7. **Tests** for every new implementation, under `tests/` (C library, executables, each scripting interface), and `make check` must pass.

Rules 4–6 decide how the clean tree must look; 1–3 and 7 decide how each PR is cut.

## 3. Decisions

| # | decision | taken |
|---|---|---|
| D1 | Where narrative lives | **CUDA_RNAFold `docs/design/<module>.md`**, one file per source module, sections keyed by symbol; upstream gets a short user doc only |
| D2 | What stays in code | **ViennaRNA's convention** (§4) |
| D3 | Proof a move is comment-only | **Gate T** (§5): token identity per commit + NEGCTL; bars once on the clean tip |
| D4 | The env knobs | **deferred to their own campaign, but they all have to go**: upstream asks for env-var additions to be kept to a minimum, and has none (§1). Not touched in this one, so the comment-only proof holds |
| D5 | PR #303 | **keep** |
| D6 | Base | **v2.8.0** (`user-contrib`); re-check before C6 |
| D7 | Tests / tools / docs upstream | **taken**: tests that run under upstream's `make check` go with their PR; `tools/` and our `docs/` stay home |
| D8 | v2.8.0 `vrna_mfe()` forcing `uniq_ML = 1` (+6.6 % wall, +60 % RSS on stock) | **work around it in our tree for now**; argue for unpinning it in its own PR during the campaign, and Luke raises it with Ronny then (§6, W1) |

## 4. The comment rule (D2: ViennaRNA's convention)

Measured from v2.8.0: .c files are **~6–8 % comment**, almost all `/* */`; headers carry the **doxygen API docs**
(`/** @brief … */`, grouped with `@ingroup`/`@addtogroup`); file headers name authors; running comments don't carry
history or measurements (narrative share 4 % in mfe.c + loops/).

So the clean tree:
- **.c/.cu/.inc: `/* */` only, short, present tense**: what a block does and any non-obvious *why*, in a few lines. Every
  `//` line becomes `/* */` or goes. No dates, measurements, devices, shas, campaign ids, people, before/after stories.
- **Public API** (`vrna_*` and the CUDA config API) gets doxygen blocks in the headers in upstream's form
  (`@brief`, `@param`, `@return`, the right `@ingroup`), so it appears in upstream's reference manual.
- **File headers**: one block naming the module and its authors, like `mfe.c`'s.
- **A trap that must not be forgotten** (the 2^32 cast, the stream ordering of pageable copies, the Lyngsø frame)
  keeps a short present-tense *why*; its story goes to the design doc.
- The comment share is *reported* by the ledger, not given a target. Upstream's 6–8 % is the reference point.

## 5. Gate T: proving a commit changed comments only (D3)

- **Per file, every commit:** `gcc -fpreprocessed -dD -E -P` (nvcc's host preprocessor for .cu) removes comments and line
  markers. Old and new output must be byte-identical.
- Binaries aren't compared: `assert()`/`__trap()` embed `__LINE__`, so a comment move changes the object file anyway.
- **NEGCTL:** change one token in one file, and Gate T must fail.
- **uncrustify is NOT comment-only**: it changes whitespace and brace placement. It gets its own commits and its own gate:
  Gate T on whitespace-normalised token streams (tokens equal, whitespace free) plus the bars.
- `tools/coverage/bars.sh` (refcheck 9/9, zeroconf, binding, knobarms) once on the clean tip.

## 6. Campaign shape: clean each PR as it is drafted (Luke, 2026-12-06)

There is no big cleanup pass first. Each PR is drafted from LFB_v2.8 and cleaned on the way into its branch, so the
cleanup and the PR's line count arrive together, and everything is reviewed once.

**Tools** (CUDA_RNAFold `tools/pr_ledger/`, run in WSL):
- `CHECKLIST.md`: upstream's CONTRIBUTING rules plus ours. **Every PR draft copies it and ticks every item with evidence.**
- `ledger.py BASE HEAD`: per file code / comment / blank / removed / narrative / `//` / getenv / names. The PR's true numbers.
- `gate.py tokens SRC PR files`: Gate T. A file taken from LFB_v2.8 must be token-equal to it after both go through upstream's
  uncrustify (that config also drops redundant braces, so both sides are canonicalised); otherwise every difference is listed
  as intended. Self-tested: comment strip and uncrustify are EQUAL; one changed identifier, operator, or string space DIFFERS.
- `gate.py style BASE PR files`: uncrustify on our lines only. Upstream v2.8.0 is itself not uncrustify-clean with 0.78.1
  (mfe.c 321 lines, params.c 191), so whole-file formatting of an upstream file would be a cosmetic change.

**Per PR, in order:**
1. Branch `pr/<id>` from `upstream/user-contrib` in its own worktree.
2. Bring in the PR's hunks from LFB_v2.8; for every comment, apply §4: keep and rewrite in upstream's style, or move its story to
   `docs/design/<module>.md` (CUDA_RNAFold). `//` → `/* */`.
3. Symbols: anything not API → `static` (or one internal header + hidden visibility for cross-file CUDA internals); API `vrna_`.
4. uncrustify on our lines (`gate.py style` CLEAN).
5. Tests in upstream's `tests/` layout; negative control; `make check` on a clean build (WSL; GPU PRs also on the 3080
   desktop via the peer session, and a Colab notebook for reviewers).
6. Gate T against LFB_v2.8; ledger; the PR text `docs/pr/<id>.md` with the filled checklist.
7. **Luke reviews the draft.** Only then push `pr/<id>` to the fork and open it as a draft PR against `user-contrib`, one at a time.
8. **Back-port the cleaned files to LFB_v2.8** in a comment-only commit (Gate T EQUAL), so the repo of record carries the same
   clean code and the narrative now lives in `docs/design/`.

**Order** (from the inventory of hunks in upstream files; see `docs/pr/README.md` when written):
defects first (CPU only, independent), then reach, then the seam, then the CUDA PR (one PR: backend + driver + build, every
default-on feature), then options one by one, then the binding. W1 (D8, the `uniq_ML` workaround) lands in LFB_v2.8 as its own
commit and becomes an argued PR at the seam stage. The knob campaign (D4) follows the comment work and must finish before the
CUDA PR is opened, since that PR may not add env vars without arguing for each.

## 7. Size and risk

- C2: ~1,300 comment blocks to judge, ~5,300 narrative lines to move, ~3,150 `//` lines to restyle. Mechanical; Gate T makes
  batching safe; Luke reviews the rule's edge cases, not every block.
- C4 is the first step that changes code. Shared device globals (`d_*`) and cross-file `rnafold_*` helpers need a
  decision per group (one translation unit, or one internal header + hidden visibility). Scope it at C1 with the fresh symbol list.
- A load-bearing comment moved out → keep a short *why* in place (§4).
- LFB_v2.8 moves while C2 runs → once D2 is signed, new commits follow §4, and the ledger runs before each push.
- Not in scope: perf work, the knob campaign (D4), the Langdon grid notebook.
