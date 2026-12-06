# Upstream PR campaign v2: index

Plan and rules: `PORT_PR_CAMPAIGN_V2.md`. Checklist every page copies: `tools/pr_ledger/CHECKLIST.md`.
All PRs target ViennaRNA **`user-contrib`** and are opened as drafts after Luke's review.

| # | PR | what | state |
|--:|---|---|---|
| 1 | #303 `pr/aux-grammar-index` | Defect A | open (draft); check its target is `user-contrib` |
| 2 | [`pr/params-cache-lock`](params-cache-lock.md) | lock the parameter cache (B+C, and `vrna_params_dirty`) | committed locally `461a4785`; make check 132/132, negctl bites; **ready for Luke** |
| 2b | `pr/salt-nolp-backtrack` | noLP backtrack misses the salt stack correction (v2.8.0 regression) | [page](salt-nolp-backtrack.md); `d7d74dd2`; make check 132/132, negctl bites; **ready for Luke**; LFB+GPU half with the peer |
| 3 | Defect E | `-j` plus plot output race | to draft |
| 4 | Build 1 | doxygen `noinst_DATA` with `--without-doc` | needs a fix written |
| 5 | Debian scheme | `posix_local` install scheme | to draft |
| 6 | G13 | RNA.py all-local | to draft |
| 7 | G5 | base-pair-stack backtrack | to draft |
| 8 | G2 | inside-engine seam | to draft |
| 9 | G3 (+G4, G6) | `vrna_mfe_batch` | to draft |
| 10 | W1 | uniq_ML workaround (argued for upstream later) | LFB commit first |
| 11 | CUDA | the accelerator | after the knob campaign |
| 12 | options | one PR per option | after 11 |
| 13 | binding | Python | last |
