# Energy parameter cache (`src/ViennaRNA/params/params.c`)

Upstream PR: `pr/params-cache-lock` ([docs/pr/params-cache-lock.md](../pr/params-cache-lock.md)).
This page is the narrative history that used to live in comments in params.c on LFB_v2.8. The code itself now
carries only short present-tense comments.

## The defect

`SPEEDUP_PARAMS` keeps one `vrna_param_t` and one `vrna_exp_param_t` in process-wide statics. `vrna_params()` and
`vrna_exp_params()` read **and write** these on every call. Even a cache hit writes the caller's `window_size`,
`min_loop_size` and `max_bp_span` into the shared copy before comparing. The nearby `#pragma omp threadprivate`
covers only `id` and `pf_id`, not the cache. `SPEEDUP_PARAMS` is defined as 1 with no way to opt out.

v2.8.0 added `vrna_params_dirty()` (upstream 9afcc617). It resets the init flags with no synchronisation, which is
one more unsynchronised writer.

## How it was measured

- `tools/params_race.c` (LFB_v2.8): **11 999 of 16 000** tables wrong without the lock, **0 of 16 000** with it.
- The LFB_v2.8 code comment quotes a different figure, 25 140 of 160 000 (15.7 %), and does not say which run
  produced it. Until that run is found, only the `tools/params_race.c` figure is cited.
- Threads that request **identical** model details corrupt nothing, because every racing `memcpy` writes the same
  bytes. That is why `RNAfold -j` never visibly broke (every record has the same model) and why the bug survived. A
  temperature or salt sweep in threads, or RNAlib driven from Python threads, does break.
- The upstream unit test `tests/params.ts` (in the PR) is the CI form of the reproducer: 8 threads × 500 requests at 8
  temperatures, with every table compared against a serial reference.

## Design choices

- **A mutex, not thread-local storage.** `vrna_param_t` is about 250 KB, and a library cannot know how many threads
  its caller runs.
- **The miss computes outside the lock.** `get_scaled_params()` allocates and does real work. Two threads that miss
  at once both compute and both store. The second store is redundant but not wrong, because each stores a complete
  table under the lock.
- **Without pthreads the cache is disabled** (`SPEEDUP_PARAMS 0`), not left racy: slower, never wrong.
- **One mutex in the upstream PR, two on LFB_v2.8.** `vrna_params_dirty()` resets both caches at once, so one lock
  keeps it simple, and the held regions are a `memcmp` plus a struct copy. The PR also drops LFB's
  `PARAM_CACHE_LOCK` macros in favour of plain `#if SPEEDUP_PARAMS`, which is the shape upstream already uses.
