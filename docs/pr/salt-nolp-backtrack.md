# PR `salt-nolp-backtrack`: apply the salt correction to stacked pairs in the noLP backtrack

- Branch: `pr/salt-nolp-backtrack` @ `d7d74dd2` (one commit, author lukethegenewriter, no co-author line)
- Base: `upstream/user-contrib` = v2.8.0 `5d2bc728`
- Negative control: `refs/tmp/saltnolp-negctl` @ `930bb035` (the test without the fix; local only)
- Found by the option matrix on LFB_v2.8 (salt × noLP), 2026-12-06; see `docs/design/salt_nolp.md`

## PR text (draft)

> With a salt concentration set (`--salt`) and lonely pairs excluded (`--noLP`), the MFE backtrack fails with
> "backtracking failed in repeat" and returns an empty structure. RNAfold prints the MFE with no structure, and
> RNAalifold additionally reports "Sequence and structure have unequal length". Either option alone is fine, and
> v2.7.2 is not affected.
>
> The noLP recursion adds the stacked pair (i+1, j-1) through `vrna_eval_stack()`, whose stack energy includes
> `P->SaltStack`. `bt_stacked_pairs()` subtracts the bare `P->stack[][]` instead, so the remaining energy never matches.
> This PR uses `vrna_en_stack()` there, as `mfe_internal.c` already does, for single sequences and alignments.
>
> The coaxial-stacking backtrack in `bt_multibranch.c` also uses the bare table, but so does its fill in
> `mfe_multibranch.c`, so it is consistent and unchanged.
>
> A new test in `tests/fold.ts` folds an 80 nt sequence and an alignment of two copies of it at 0.2 M salt with noLP,
> and checks that the structure is not empty and that its energy equals the MFE. It fails without the fix.

## Checklist

### Before any PR
- [ ] Changes discussed with the core developers first. **Luke** (one issue could cover this and params-cache-lock)
- [ ] CLA agreed. **Luke**

### The branch
- [x] Cut from `upstream/user-contrib`; targets **`user-contrib`**
- [ ] On the fork, opened as a **draft**. *After Luke's review*
- [x] Atomic: one fix and its test in one commit
- [x] Descriptive commit message (symptom, cause, fix, test)
- [x] No cosmetic changes (2 lines changed in bt_internal.c)
- [x] No generated files
- [x] No `Co-Authored-By: Claude`

### The code
- [x] `gate.py style upstream/user-contrib pr/salt-nolp-backtrack src/ViennaRNA/backtrack/bt_internal.c`: **CLEAN**
- [x] No new symbols (uses the existing public `vrna_en_stack()`, declared in `eval/internal.h`, already included)
- [x] C-style comments only; narrative 0; no new environment variables
- [x] Gate T: not applicable (new fix, not taken from LFB_v2.8; LFB_v2.8 takes it back from here)

### Tests (3080 desktop, gcc 16.2.1, check 0.15.2; blobs bt_internal.c 43692f3f, fold.ts aca32bde)
- [x] Test case added to `tests/fold.ts` (`Salt_Correction` / `test_vrna_mfe_salt_noLP`), single sequence and alignment
- [x] `make check`: TOTAL 132, PASS 132; `fold.log` "ok 2 ... test_vrna_mfe_salt_noLP: Passed", Checks 4, Failures 0
- [x] Negative control fails: `fold.ts:59 ... Assertion '... strchr (structure, '(') ... != ((void *)0)' failed`
- [x] RNAfold `--salt=0.2 --noLP` on a 30-record fixture: 0 warnings, 0 empty structures (unpatched: 30/30 empty).
  On all 30 records the energy equals RNAeval `--salt=0.2` of the printed structure, and equals the unpatched MFE.
- [x] RNAalifold `--salt=0.2 --noLP`, one hand-made 3-sequence alignment: unpatched fails as above; fixed prints a
  structure. This only shows that the comparative path runs.

## Ledger
| file | code+ | cmt+ | blank+ | del | narr | // | getenv | names |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `src/ViennaRNA/backtrack/bt_internal.c` | 2 | 0 | 0 | 2 | 0 | 0 | 0 | 0 |
| `tests/fold.ts` | 36 | 4 | 7 | 0 | 0 | 0 | 0 | 0 |
| **total** | **38** | **4** | **7** | **2** | **0** | **0** | **0** | **0** |
