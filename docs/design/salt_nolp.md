# Salt correction with noLP

Upstream PR: `pr/salt-nolp-backtrack` ([docs/pr/salt-nolp-backtrack.md](../pr/salt-nolp-backtrack.md)).

## What was found (2026-12-06)

The option matrix on the 3080 desktop flagged one pair out of 36: `--salt` with `--noLP`. The GPU and CPU routes
differed on every record of `tests/fixtures/asc.fa`. The same hashes reproduced on the laptop RTX 3050, so it does not
depend on the card or the toolchain.

- **CPU route (= upstream v2.8.0):** the MFE value is right, but the backtrack fails on every record and the
  structure is empty. v2.7.2 does not fail, and neither option alone fails.
- **GPU route (= stock v2.7.2, byte for byte):** a valid structure, but the reported energy is too low by
  `SaltStack` (0.02 kcal/mol at 0.2 M) per stacked pair, because the noLP stack term in `hp_mb_loop.cu`
  (`stack_row_cell`) leaves `SaltStack` out. It was left out on purpose: v2.7.2's fill did the same, and byte-identity
  with upstream was the bar. In 25 of 30 records the GPU structure is also the v2.8.0 optimum; in 5 it is 0.01 to
  0.05 kcal/mol above it.

## Cause

v2.8.0 rewrote `eval/eval_internal.c`, and `en_stack()` now adds `P->SaltStack`. The noLP fill reaches it through
`vrna_eval_stack()` (`mfe.c`, `mfe_window.c`). `backtrack/bt_internal.c` `bt_stacked_pairs()` still subtracted the bare
`P->stack[][]`. The coaxial-stacking fill and backtrack both use the bare table, so they agree with each other.

## Why the parity bars missed it

Our parity bars compare the GPU route against the CPU route. The CPU route printed no structure, so there was nothing
to compare except energies, and the option matrix was the only bar that included this pair. Bars should also compare
against RNAeval of the printed structure.

## Plan

1. Upstream: two lines in `bt_internal.c` plus a test (the PR above).
2. LFB_v2.8: take the same two lines back, and add `SaltStack` to the GPU's noLP stack term(s). Both go in one commit,
   because the host backtrack must match the GPU fill. Bar: option matrix 36/36, GPU equal to the fixed CPU route, and
   the energy equal to RNAeval on every record.
