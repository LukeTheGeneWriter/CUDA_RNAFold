#!/usr/bin/env python3
# Writes performance_checks.ipynb: an A100 session that maps WHERE the time goes, not a promotion bar.
#   A  wall time over a grid of record length x record count (3-D surface, heatmaps, scaling slopes)
#   B  the CPU on the cheap corner of the grid: speedup surface + byte-identical outputs
#   D  per-run diagnostics on a shared clock: chunk spans (init / sweep / backtrack), record output times,
#      GPU util / clocks / power / VRAM, host CPU / RSS / threads
#   E  the kernel timeline (Nsight Systems): what the GPU is doing at every instant, grouped by stage
#      (modular decomposition, c ring, int_loop, hp/mb, fML, G-quad, device backtrack, copies)
# Usage: python3 tools/make_nb_performance_checks.py performance_checks.ipynb
import json, sys

cells = []
def md(s):   cells.append(("markdown", s))
def code(s): cells.append(("code", s))

md(r"""# performance_checks: where RNAfold's time goes on the A100

A map, not a bar: nothing here decides a default. It measures the branch named in the parameters cell with **its default
environment** (plus one "both" arm: `RNA_DEVICE_BT=1 RNA_BT_PIPELINE=1`).

| § | what | output |
|---|---|---|
| 0 | parameters, build, GPU and host description | `perf.json["machine"]` |
| A | **wall time over record length × record count** (`LENGTHS` × `COUNTS`, `REPS` reps, ascending first rep, shuffled after) | 3-D surface (static + interactive), heatmaps of wall, throughput, time per record, chunks, GPU share, peak RSS / VRAM, GPU util; scaling slopes; time split per cell |
| B | the CPU (`RNA_GPU=0 -j<cores>`) on every cell predicted under `CPU_CAP_S` | speedup heatmap; **every overlapping cell must be byte-identical** |
| D | `TIMELINE` cases with samplers every `SAMPLE_MS` | one figure per case on a shared clock: chunk spans, record output, GPU util / clocks / power / VRAM, host CPU / RSS / threads |
| E | the same cases under **Nsight Systems** (`--cuda-graph-trace=node`) | GPU busy by stage over time, zoomed Gantt charts (early / mid / late, plus an interactive one), per-row stage cost, kernel / copy / host-API tables, GPU idle gaps, kernel concurrency |
| F | summary and the results zip | `performance_checks.zip` |

**Stages.** Kernels are grouped by name (section 0's `category()`): *modular decomposition* (`modular_decomposition`, `md_sparse_*`,
`md_close_row`, `md_flush_rows`, `fmli`, `pack_fml`, `load_fML`, `load_min_fML`, `init_fML`, `init_fml16`, `init_base`),
*c ring* (`c_ring_store`, `c_flush_rows`, `load_my_c`, `init_my_c`), *int_loop* (`int_loop_*`, Lyngsø `ly_*`, `gq_internal`),
*hp/mb + new c* (`hp_mb_3p`, `stack_row`, `new_c`, `nolp_init`, `pack_hc`), *fML scan* (`fml_scan`, `fml_prev`), *G-quad*
(`gq_*`), *device backtrack* (`dbt_*`), plus copies and memsets. Anything unmatched is reported as *other kernel* by name.

**Clocks.** D's samplers count from the process launch; the binary's own trace (`RNA_RECORD_TRACE`, per record and per chunk)
counts from its first traced event and is placed by aligning the last chunk's exit with the process exit (± teardown,
a few ms). E's kernel times come from the profiler; the chunk spans are aligned on the first sweep kernel.

**Reading it.** The profiler adds overhead (E prints how much against D's unprofiled wall), so take E's *shares* and
*shapes*, and A / D's *seconds*. `RNA_GPU_VERBOSE=1` is set in every arm alike (it prints; it does not synchronise).

About 70–90 min on an A100-80GB at the default parameters (A ≈ 30 min at `REPS = 3`, B ≈ 15, D ≈ 4, E ≈ 10 plus the
profiler install), plus about 6 min of build. Every run is saved to `perf.json` as it finishes; rerunning a cell on the
same VM resumes.

**If a cell errors on Colab, send the traceback rather than accepting a suggested fix** (an AI edit once turned a crash
into a silent skip). Send back `performance_checks.zip`.
""")

md(r"""## Parameters""")
code(r"""BRANCH     = "LFB_v2.8"              # branch, tag or commit of github.com/lukethegenewriter/CUDA_RNAFold (LFB rebased onto ViennaRNA v2.8.0)
PREBUILT   = ""                      # path of an already built tree: skips clone + build (rehearsal)
LENGTHS    = [100, 250, 500, 1000, 2000, 3500, 5601]      # record length (nt)
COUNTS     = [1, 10, 50, 200, 400, 1000, 3000]            # records per run
REPS       = 3                       # A: repetitions per cell
CELL_CAP_S = 300                     # A: a cell slower than this (rep 1) skips every cell at least as long AND as many
CPU_ARM    = True                    # B on/off
CPU_CAP_S  = 120                     # B: run the CPU only where its predicted wall is under this
SEED       = 20261130                # sequences are random ACGU, fixed per (length, count)
SAMPLE_MS  = 100                     # D / A: nvidia-smi and host sampling period
TIMELINE   = [  # (name, length, count, extra environment) -- D and E
    ("production_5601x400",  5601,  400, {}),
    ("production_both",      5601,  400, {"RNA_DEVICE_BT": "1", "RNA_BT_PIPELINE": "1"}),
    ("many_1200x3000",       1200, 3000, {}),
    ("small_500x50",          500,   50, {}),
]
NSYS       = True                    # E on/off
ZOOM_ROWS  = 4                       # E: a zoom window spans this many sweep rows
OUT        = "/content/perf"
""")

md(r"""## 0. Build, machine, helpers""")
code(r"""import json, os, re, subprocess, sys, time, random, hashlib, zipfile, glob, shutil, threading, math, sqlite3
import statistics as st
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

def sh(cmd, check=True, quiet=False, cwd=None):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=cwd)
    if not quiet:
        out = (p.stdout or "") + (p.stderr or "")
        if out.strip(): print(out.strip()[-4000:])
    if check and p.returncode != 0: raise SystemExit("failed: %s" % cmd)
    return p

for d in ("", "/fa", "/logs", "/plots", "/nsys"): os.makedirs(OUT + d, exist_ok=True)
FA, LOG, PLOT, NSD = OUT + "/fa", OUT + "/logs", OUT + "/plots", OUT + "/nsys"
RES_PATH = OUT + "/perf.json"
RES = json.load(open(RES_PATH)) if os.path.exists(RES_PATH) else {}
def save():
    json.dump(RES, open(RES_PATH + ".tmp", "w"), indent=1); os.replace(RES_PATH + ".tmp", RES_PATH)

GPU = sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader", quiet=True).stdout.strip()
NPROC = int(sh("nproc", quiet=True).stdout.strip())
MEMTOTAL_MB = int(open("/proc/meminfo").read().split("MemTotal:")[1].split()[0]) // 1024
print(GPU, "|", NPROC, "cores |", MEMTOTAL_MB, "MB host RAM")

if PREBUILT:
    D = PREBUILT
else:
    sh("apt-get -qq update > /dev/null 2>&1", check=False, quiet=True)
    sh("apt-get -qq install -y gengetopt libtool help2man bison flex libmpfr-dev xxd texinfo doxygen procps > /dev/null 2>&1",
       check=False, quiet=True)
    REPO = "/content/CUDA_RNAFold"
    if not os.path.isdir(REPO + "/.git"):
        sh("git clone -q https://github.com/lukethegenewriter/CUDA_RNAFold.git %s" % REPO)
    sh("git fetch -q origin", cwd=REPO)
    ref = BRANCH if sh("git rev-parse -q --verify origin/%s" % BRANCH, check=False, quiet=True, cwd=REPO).returncode else "origin/" + BRANCH
    D = "/content/build"
    if not os.path.isdir(D): sh("git worktree add -q --detach %s %s" % (D, ref), cwd=REPO)
    else:                    sh("git checkout -q --detach %s" % ref, cwd=D)
SHA = sh("git log -1 --format='%h %ad %s' --date=short", quiet=True, cwd=D).stdout.strip()
BIN = D + "/src/bin/RNAfold"
print("tree:", SHA[:110])

COMMON = ("--without-perl --without-python --without-swig --without-doc "
          "--without-rnaxplorer --without-forester --without-kinfold --without-rnalocmin")
stamp, BUILD_LOG = D + "/.perf_built", OUT + "/build.log"
if PREBUILT or (os.path.exists(BIN) and os.path.exists(stamp) and open(stamp).read() == SHA):
    print("already built")
else:
    sh("for f in src/dlib-*.tar.* src/libsvm-*.tar.gz; do [ -f \"$f\" ] && tar -xf \"$f\" -C src/; done; true",
       check=False, quiet=True, cwd=D)
    sh("chmod +x doc/man2rst.py 2>/dev/null; true", check=False, quiet=True, cwd=D)
    t0 = time.time()
    ok = subprocess.run("./autogen.sh > %s 2>&1 && ./configure %s >> %s 2>&1 && (make -j%d >> %s 2>&1 || make -j%d >> %s 2>&1)"
                        % (BUILD_LOG, COMMON, BUILD_LOG, NPROC, BUILD_LOG, NPROC, BUILD_LOG), shell=True, cwd=D).returncode == 0
    print("build %s in %.0f s" % ("OK" if ok else "FAILED", time.time() - t0))
    if not ok: print(open(BUILD_LOG).read()[-3000:]); raise SystemExit("build failed: see %s" % BUILD_LOG)
    open(stamp, "w").write(SHA)
if "libcudart" not in sh("ldd %s" % BIN, check=False, quiet=True).stdout:
    raise SystemExit("RNAfold is not linked against the CUDA runtime: this build cannot use the GPU")
strings = sh("strings %s" % BIN, check=False, quiet=True).stdout
for key in ("sweep shape", "RNA_RECORD_TRACE", "chunks.csv"):
    if key not in strings: raise SystemExit("the binary lacks %r: too old a tree for this notebook" % key)
print("RNAfold links CUDA and carries the sweep report and the record/chunk trace")

RES["machine"] = {"gpu": GPU, "nproc": NPROC, "host_ram_mb": MEMTOTAL_MB, "tree": SHA, "branch": BRANCH,
                  "nvidia_smi_q": sh("nvidia-smi -q | head -80", check=False, quiet=True).stdout,
                  "lscpu": sh("lscpu | head -20", check=False, quiet=True).stdout}
save()
print(sh("nvidia-smi --query-gpu=clocks.max.sm,clocks.max.mem,power.limit,pcie.link.gen.current,pcie.link.width.current "
         "--format=csv", check=False, quiet=True).stdout)

# ------------------------------------------------------------------ stages
CATS = [("device backtrack",      ("dbt_",)),
        ("c ring",                ("c_ring", "c_flush_rows", "load_my_c", "init_my_c")),
        ("modular decomposition", ("modular_decomposition", "md_sparse", "md_close_row", "md_flush_rows", "fmli",
                                   "pack_fml", "load_fml", "load_min_fml", "init_fml", "init_base")),
        ("int_loop",              ("int_loop", "ly_", "gq_internal")),
        ("hp/mb + new c",         ("hp_mb", "stack_row", "new_c", "nolp_init", "pack_hc")),
        ("fML scan",              ("fml_scan", "fml_prev")),
        ("G-quad",                ("gq_",))]
def category(name):
    n = name.lower()
    for cat, keys in CATS:
        if any(k in n for k in keys): return cat
    return "other kernel"
CAT_COLORS = {"modular decomposition": "#4C72B0", "c ring": "#DD8452", "int_loop": "#55A868", "hp/mb + new c": "#C44E52",
              "fML scan": "#8172B3", "G-quad": "#937860", "device backtrack": "#DA8BC3", "other kernel": "#8C8C8C",
              "memcpy HtoD": "#CCB974", "memcpy DtoH": "#64B5CD", "memcpy DtoD": "#2F4F4F", "memcpy other": "#A0A060",
              "memset": "#C8C8C8",
              "host: sync/wait": "#E15759", "host: memcpy": "#F1CE63", "host: launch": "#59A14F",
              "host: alloc/free": "#B07AA1", "host: other": "#BAB0AC"}
SPAN_COLORS = {"init": "#9E9E9E", "sweep": "#4C72B0", "backtrack": "#DA8BC3", "tail": "#F1CE63"}

# ------------------------------------------------------------------ inputs
def fasta(L, N):
    p = "%s/L%d_N%d.fa" % (FA, L, N)
    if not os.path.exists(p):
        rng = random.Random(SEED * 1000003 + L * 7919 + N)
        with open(p + ".tmp", "w") as f:
            for k in range(N):
                f.write(">r%d_L%d\n%s\n" % (k, L, "".join(rng.choices("ACGU", k=L))))
        os.replace(p + ".tmp", p)
    return p

# ------------------------------------------------------------------ samplers
GPU_FIELDS = "utilization.gpu,utilization.memory,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu"
for extra in ("clocks_event_reasons.active", "clocks_throttle_reasons.active"):
    if sh("nvidia-smi --query-gpu=%s --format=csv,noheader" % extra, check=False, quiet=True).returncode == 0:
        GPU_FIELDS += "," + extra; break

class GpuSampler:
    def __init__(self, path): self.path = path
    def start(self):
        self.f = open(self.path, "w"); self.t0 = time.time()
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp," + GPU_FIELDS, "--format=csv,noheader,nounits",
                                   "-lms", str(SAMPLE_MS)], stdout=self.f, stderr=subprocess.DEVNULL)
    def stop(self):
        self.p.terminate(); self.p.wait(); self.f.close()

def read_gpu(path, t_launch, t_sampler):
    names = ["timestamp"] + GPU_FIELDS.split(",")
    rows = [[x.strip() for x in line.split(",")] for line in open(path)]
    rows = [r for r in rows if len(r) == len(names)]
    if not rows: return None
    g = pd.DataFrame(rows, columns=names)
    ts = pd.to_datetime(g["timestamp"], format="%Y/%m/%d %H:%M:%S.%f", errors="coerce")
    g["t"] = (ts - ts.iloc[0]).dt.total_seconds() + (t_sampler - t_launch)   # first sample ~ sampler start
    for c in names[1:]:
        if "reasons" in c: g[c] = g[c].map(lambda v: int(v, 16) if isinstance(v, str) and v.startswith("0x") else np.nan)
        else:              g[c] = pd.to_numeric(g[c], errors="coerce")
    return g

class HostSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); self.rows = []; self.halt = threading.Event(); self.pid = None
    @staticmethod
    def cpu():
        v = list(map(int, open("/proc/stat").readline().split()[1:])); return sum(v), v[3] + v[4]
    def run(self):
        prev = self.cpu()
        while not self.halt.is_set():
            time.sleep(SAMPLE_MS / 1000.0)
            cur = self.cpu(); dt, di = cur[0] - prev[0], cur[1] - prev[1]; prev = cur
            rss = thr = np.nan
            try:
                s = open("/proc/%d/status" % self.pid).read()
                rss = int(re.search(r"VmRSS:\s+(\d+)", s).group(1)) / 1024.0
                thr = int(re.search(r"Threads:\s+(\d+)", s).group(1))
            except Exception: pass
            self.rows.append((time.time(), 100.0 * (dt - di) / dt if dt > 0 else np.nan, rss, thr))

# ------------------------------------------------------------------ one run
def parse_err(s):
    d = {"sweeps": 0, "iterations": 0, "cells": 0}
    for m in re.finditer(r"sweep shape: (\d+) iterations, (\d+) active record-rows, (\d+) cells", s):
        d["sweeps"] += 1; d["iterations"] += int(m.group(1)); d["cells"] += int(m.group(3))
    for key, pat in (("stage", r"stage timing \(s\):([^\n]*)"), ("phase", r"phase timing \(s\):([^\n]*)")):
        found = re.findall(pat, s)
        if found: d[key] = {k: float(v) for k, v in re.findall(r"([A-Za-z_+\-]+)=(-?[0-9.]+)", found[-1].split("||")[0])}
    d["gpu_on"]     = "GPU acceleration ON" in s
    d["dbt_active"] = "RNA_DEVICE_BT ACTIVE" in s
    return d

def read_trace(base):
    rec = ch = None
    p = base + ".trace.csv"
    if os.path.exists(p) and os.path.getsize(p) > 0:
        rec = pd.read_csv(p)
    if os.path.exists(p + ".chunks.csv") and os.path.getsize(p + ".chunks.csv") > 0:
        ch = pd.read_csv(p + ".chunks.csv")
        if len(ch) == 0: ch = None
    return rec, ch

def span_summary(ch):
    if ch is None: return {}
    e = ch.copy()
    last = e["bt_t1"].fillna(e["sweep_t1"]).fillna(e["init_t1"])
    return {"chunks": int(len(e)),
            "init_s":  float((e["init_t1"] - e["enter"]).clip(lower=0).sum()),
            "sweep_s": float((e["sweep_t1"] - e["init_t1"]).clip(lower=0).sum()),
            "bt_s":    float((e["bt_t1"] - e["sweep_t1"]).clip(lower=0).sum()),
            "tail_s":  float((e["exit"] - last).clip(lower=0).sum()),
            "window_s": float(e["exit"].max() - e["enter"].min())}

def run(tag, fa, extra=None, args=("--noPS",), sample=False, prefix=None):
    base = "%s/%s" % (LOG, tag)
    env = {k: v for k, v in os.environ.items() if not k.startswith("RNA_")}
    env["RNA_GPU_VERBOSE"] = "1"; env["RNA_RECORD_TRACE"] = base + ".trace.csv"
    env.update(extra or {})
    for p in glob.glob(base + ".trace.csv*"): os.remove(p)
    gs = GpuSampler(base + ".gpu.csv") if sample else None
    hs = HostSampler() if sample else None
    if gs: gs.start()
    with open(fa) as fi, open(base + ".out", "w") as fo, open(base + ".err", "w") as fe:
        t_launch = time.time(); w0 = time.perf_counter()
        p = subprocess.Popen((prefix or []) + [BIN] + list(args), stdin=fi, stdout=fo, stderr=fe, env=env)
        if hs: hs.pid = p.pid; hs.start()
        _, status, ru = os.wait4(p.pid, 0)
        wall = time.perf_counter() - w0
        p.returncode = os.waitstatus_to_exitcode(status)
    if hs: hs.halt.set(); hs.join()
    if gs: gs.stop()
    err = open(base + ".err", errors="replace").read()
    r = {"tag": tag, "rc": p.returncode, "wall": wall, "maxrss_mb": ru.ru_maxrss / 1024.0,
         "user_s": ru.ru_utime, "sys_s": ru.ru_stime, "env": extra or {}, "args": list(args),
         "sha": hashlib.sha256(open(base + ".out", "rb").read()).hexdigest()[:16]}
    r.update(parse_err(err))
    rec, ch = read_trace(base)
    if rec is not None:
        r["routes"] = {k: int(v) for k, v in rec["route"].value_counts().items()}
        r["last_out"] = float(rec["out_t"].max())
    r["spans"] = span_summary(ch)
    if gs:
        g = read_gpu(base + ".gpu.csv", t_launch, gs.t0)
        if g is not None and len(g):
            r["gpu_samples"] = {"n": int(len(g)), "vram_peak_mb": float(g["memory.used"].max()),
                                "util_mean": float(g["utilization.gpu"].mean()), "sm_clock_mean": float(g["clocks.sm"].mean()),
                                "power_max_w": float(g["power.draw"].max())}
        h = pd.DataFrame(hs.rows, columns=["t", "cpu", "rss", "thr"])
        if len(h): r["host_samples"] = {"cpu_mean": float(h["cpu"].mean()), "threads_max": float(h["thr"].max())}
        r["_t_launch"], r["_t_sampler"] = t_launch, gs.t0
        h["t"] = h["t"] - t_launch
        h.to_csv(base + ".host.csv", index=False)
    if p.returncode != 0:
        print("  !! %s exited %d -- tail of stderr:\n%s" % (tag, p.returncode, err[-1500:]))
    return r

def fmt_s(x): return "%.2f s" % x if x < 100 else "%.0f s" % x
print("helpers ready; stages:", ", ".join(c for c, _ in CATS))
""")

md(r"""## A. Wall time over length × count (GPU, default environment)

Rep 1 runs the cells in ascending `count × length²`; a cell over `CELL_CAP_S` skips every cell at least as long and as
many. Later reps shuffle the order (a drift does not line up with the grid). A warm-up run is discarded.""")
code(r"""GRID = [(L, N) for L in LENGTHS for N in COUNTS]
RES.setdefault("grid", {}); skip = set(RES.get("grid_skip", []))
def gkey(arm, L, N, rep): return "%s|%d|%d|%d" % (arm, L, N, rep)

if "warmup" not in RES:
    w = run("warmup", fasta(1000, 200)); RES["warmup"] = w; save()
    print("warm-up (discarded): %s, %d sweep(s)" % (fmt_s(w["wall"]), w["sweeps"]))
order1 = sorted(GRID, key=lambda c: c[1] * c[0] ** 2)
t_all = time.time()
for rep in range(REPS):
    order = order1 if rep == 0 else random.Random(SEED + rep).sample(order1, len(order1))
    for (L, N) in order:
        k = gkey("gpu", L, N, rep)
        if k in RES["grid"] or "%d|%d" % (L, N) in skip: continue
        r = run("A_L%d_N%d_r%d" % (L, N, rep), fasta(L, N), sample=True)
        RES["grid"][k] = r; save()
        rt = r.get("routes", {})
        print("rep %d  L %5d  N %5d  %9s  chunks %-3s gpu/cpu records %s/%s  rss %5.0f MB  vram %6.0f MB  util %3.0f%%%s"
              % (rep + 1, L, N, fmt_s(r["wall"]), r["sweeps"], rt.get("gpu", 0), rt.get("cpu", 0), r["maxrss_mb"],
                 r.get("gpu_samples", {}).get("vram_peak_mb", float("nan")), r.get("gpu_samples", {}).get("util_mean", float("nan")),
                 "" if r["rc"] == 0 else "  RC %d" % r["rc"]))
        if rep == 0 and r["wall"] > CELL_CAP_S:
            for (L2, N2) in GRID:
                if L2 >= L and N2 >= N and (L2, N2) != (L, N): skip.add("%d|%d" % (L2, N2))
            RES["grid_skip"] = sorted(skip); save()
            print("   over CELL_CAP_S: skipping %d dominated cell(s)" % len(skip))
print("A done in %.1f min; %d cell(s) skipped" % ((time.time() - t_all) / 60, len(skip)))
bad = [k for k, r in RES["grid"].items() if r["rc"] != 0]
if bad: print("!! nonzero exit in", bad)
""")

md(r"""## B. The CPU on the cheap corner, and exactness

`RNA_GPU=0 -j<cores>` is calibrated on one run (1000 nt × `cores` records), then run once on every cell whose predicted
wall is under `CPU_CAP_S`. Every CPU arm must show **no sweep** (positive evidence that it did not use the GPU), and its
output must be **byte-identical** to the GPU's on the same input.""")
code(r"""RES.setdefault("cpu", {})
CPU_ENV, CPU_ARGS = {"RNA_GPU": "0"}, ("--noPS", "-j%d" % NPROC)
if CPU_ARM:
    if "calib" not in RES["cpu"]:
        c = run("B_calib", fasta(1000, NPROC), CPU_ENV, CPU_ARGS)
        if c["sweeps"]: raise SystemExit("RNA_GPU=0 still swept on the GPU: the CPU arm would not be a CPU arm")
        RES["cpu"]["calib"] = c; save()
    a = RES["cpu"]["calib"]["wall"] / 1000.0 ** 3
    def est(L, N): return math.ceil(N / NPROC) * a * L ** 3 + 0.3
    todo = sorted([(L, N) for (L, N) in GRID if est(L, N) <= CPU_CAP_S], key=lambda c: est(*c))
    print("CPU: %.2f s per 1000-nt record per core; %d of %d cells predicted under %d s" % (a * 1e9, len(todo), len(GRID), CPU_CAP_S))
    for (L, N) in todo:
        k = "%d|%d" % (L, N)
        if k in RES["cpu"]: continue
        r = run("B_L%d_N%d" % (L, N), fasta(L, N), CPU_ENV, CPU_ARGS)
        if r["sweeps"]: r["bad"] = "swept on the GPU under RNA_GPU=0"
        RES["cpu"][k] = r; save()
        print("L %5d  N %5d  CPU %9s (predicted %s)%s" % (L, N, fmt_s(r["wall"]), fmt_s(est(L, N)), "  !! " + r["bad"] if "bad" in r else ""))
exact = {}
for (L, N) in GRID:
    c, g = RES["cpu"].get("%d|%d" % (L, N)), RES["grid"].get(gkey("gpu", L, N, 0))
    if c and g: exact["%d|%d" % (L, N)] = (c["sha"] == g["sha"])
RES["exact"] = exact; save()
nbad = [k for k, v in exact.items() if not v]
print("exactness: %d cell(s) compared, %s" % (len(exact), "ALL byte-identical" if not nbad else "!! DIFFER: " + ", ".join(nbad)))
""")

md(r"""## C. Plots for A and B""")
code(r"""rows = []
for k, r in RES["grid"].items():
    arm, L, N, rep = k.split("|"); L, N = int(L), int(N)
    sp, gsm, rt = r.get("spans", {}), r.get("gpu_samples", {}), r.get("routes", {})
    rows.append(dict(L=L, N=N, rep=int(rep), wall=r["wall"], rss=r["maxrss_mb"], vram=gsm.get("vram_peak_mb", np.nan),
                     util=gsm.get("util_mean", np.nan), chunks=r["sweeps"], gpu_rec=rt.get("gpu", 0), cpu_rec=rt.get("cpu", 0),
                     init=sp.get("init_s", 0), sweep=sp.get("sweep_s", 0), bt=sp.get("bt_s", 0), tail=sp.get("tail_s", 0),
                     window=sp.get("window_s", 0)))
G = pd.DataFrame(rows)
A = G.groupby(["L", "N"]).agg(wall=("wall", "median"), wmin=("wall", "min"), wmax=("wall", "max"), reps=("wall", "size"),
                              rss=("rss", "max"), vram=("vram", "max"), util=("util", "median"), chunks=("chunks", "max"),
                              gpu_rec=("gpu_rec", "max"), cpu_rec=("cpu_rec", "max"), init=("init", "median"),
                              sweep=("sweep", "median"), bt=("bt", "median"), tail=("tail", "median"),
                              window=("window", "median")).reset_index()
A["spread_pct"] = 100 * (A["wmax"] - A["wmin"]) / A["wall"]
A["dp_cells"] = A["N"] * A["L"] * (A["L"] + 1) / 2
A["mcells_per_s"] = A["dp_cells"] / A["wall"] / 1e6
A["ms_per_record"] = 1000 * A["wall"] / A["N"]
A["gpu_share"] = 100 * A["gpu_rec"] / (A["gpu_rec"] + A["cpu_rec"]).replace(0, np.nan)
cpu = {tuple(map(int, k.split("|"))): r["wall"] for k, r in RES["cpu"].items() if k != "calib" and "bad" not in r}
A["cpu_wall"] = [cpu.get((L, N), np.nan) for L, N in zip(A["L"], A["N"])]
A["speedup"] = A["cpu_wall"] / A["wall"]
A.to_csv(PLOT + "/grid.csv", index=False)
def piv(col): return A.pivot(index="N", columns="L", values=col).reindex(index=COUNTS, columns=LENGTHS)
def savefig(fig, name): fig.savefig("%s/%s.png" % (PLOT, name), dpi=130, bbox_inches="tight"); plt.show()

# 3-D surfaces: wall, then log10(wall)
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
W = piv("wall")
X, Y = np.meshgrid(np.log10(LENGTHS), np.log10(COUNTS))
for zlog in (False, True):
    fig = plt.figure(figsize=(12, 8)); ax = fig.add_subplot(111, projection="3d")
    Z = np.log10(W.values) if zlog else W.values
    ok = np.isfinite(Z)
    if ok.all():
        ax.plot_surface(X, Y, Z, cmap="viridis", edgecolor="k", linewidth=0.3, alpha=0.9)
    elif ok.sum() >= 3:   # skipped cells: triangulate what was measured
        ax.plot_trisurf(X[ok], Y[ok], Z[ok], cmap="viridis", edgecolor="k", linewidth=0.2, alpha=0.9)
    ax.scatter(X[ok], Y[ok], Z[ok], c="k", s=8)
    ax.set_xticks(np.log10(LENGTHS)); ax.set_xticklabels(LENGTHS, fontsize=8)
    ax.set_yticks(np.log10(COUNTS)); ax.set_yticklabels(COUNTS, fontsize=8)
    ax.set_xlabel("record length (nt, log)"); ax.set_ylabel("records (log)")
    ax.set_zlabel("log10 wall (s)" if zlog else "wall (s)")
    ax.set_title("RNAfold wall time, %s, median of %d rep(s)%s" % (GPU.split(",")[0], REPS, ", log scale" if zlog else ""))
    ax.view_init(elev=24, azim=-128)
    savefig(fig, "A_surface%s" % ("_log" if zlog else ""))
try:
    import plotly.graph_objects as go
    fig = go.Figure(go.Surface(x=LENGTHS, y=COUNTS, z=W.values, colorscale="Viridis",
                               hovertemplate="L %{x} nt<br>N %{y}<br>wall %{z:.2f} s<extra></extra>"))
    fig.update_layout(title="wall time (interactive; drag to rotate)", height=700,
                      scene=dict(xaxis=dict(title="length (nt)", type="log"), yaxis=dict(title="records", type="log"),
                                 zaxis=dict(title="wall (s)", type="log")))
    fig.write_html(PLOT + "/A_surface_interactive.html"); fig.show()
except Exception as e:
    print("plotly surface skipped:", e)

def heat(col, title, fmt, name, log=False, cmap="viridis"):
    P = piv(col); data = P.values.astype(float)
    fig, ax = plt.subplots(figsize=(9, 6))
    show = np.log10(data) if log else data
    im = ax.imshow(np.ma.masked_invalid(show), origin="lower", cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(LENGTHS))); ax.set_xticklabels(LENGTHS); ax.set_xlabel("record length (nt)")
    ax.set_yticks(range(len(COUNTS))); ax.set_yticklabels(COUNTS); ax.set_ylabel("records")
    finite = show[np.isfinite(show)]; mid = (finite.min() + finite.max()) / 2 if finite.size else 0
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if np.isfinite(data[i, j]):
                ax.text(j, i, fmt % data[i, j], ha="center", va="center", fontsize=8,
                        color="white" if show[i, j] < mid else "black")
    fig.colorbar(im, ax=ax, label=("log10 " if log else "") + title)
    ax.set_title(title); savefig(fig, name)

heat("wall", "wall (s)", "%.3g", "A_heat_wall", log=True)
heat("spread_pct", "rep spread (max-min)/median %", "%.1f", "A_heat_spread", cmap="magma")
heat("mcells_per_s", "throughput (million DP cells / s)", "%.3g", "A_heat_throughput", log=True)
heat("ms_per_record", "time per record (ms)", "%.3g", "A_heat_ms_per_record", log=True)
heat("chunks", "GPU chunks (sweeps)", "%d", "A_heat_chunks")
heat("gpu_share", "records folded on the GPU (%)", "%.0f", "A_heat_gpu_share", cmap="cividis")
heat("rss", "peak host RSS (MB)", "%.0f", "A_heat_rss", log=True)
heat("vram", "peak VRAM used (MB, nvidia-smi)", "%.0f", "A_heat_vram")
heat("util", "median GPU utilisation (%, nvidia-smi)", "%.0f", "A_heat_util")
if A["speedup"].notna().any():
    heat("speedup", "speedup over the CPU (RNA_GPU=0, -j%d)" % NPROC, "%.3g", "B_heat_speedup", log=True, cmap="plasma")

# scaling: wall against N for each L, and against L for each N, with local log-log slopes
fig, axs = plt.subplots(1, 2, figsize=(15, 5.5))
for L in LENGTHS:
    s = A[A.L == L].sort_values("N"); axs[0].plot(s.N, s.wall, "o-", label="L %d" % L)
for N in COUNTS:
    s = A[A.N == N].sort_values("L"); axs[1].plot(s.L, s.wall, "o-", label="N %d" % N)
for ax, xl in zip(axs, ("records", "record length (nt)")):
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(xl); ax.set_ylabel("wall (s)"); ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=8)
axs[0].set_title("wall vs records"); axs[1].set_title("wall vs length"); savefig(fig, "A_scaling")
def slopes(by, along):
    out = {}
    for v, s in A.groupby(by):
        s = s.sort_values(along); x, y = np.log10(s[along].values), np.log10(s["wall"].values)
        out[int(v)] = ["%.2f" % ((y[i + 1] - y[i]) / (x[i + 1] - x[i])) for i in range(len(x) - 1)]
    return out
print("local slope d log(wall) / d log(records), per length:")
for L, sl in slopes("L", "N").items(): print("  L %5d: %s" % (L, " ".join(sl)))
print("local slope d log(wall) / d log(length), per count:")
for N, sl in slopes("N", "L").items(): print("  N %5d: %s" % (N, " ".join(sl)))

# where each cell's wall goes (chunk spans from RNA_RECORD_TRACE, medians over reps)
S = A.sort_values(["L", "N"]).copy()
S["gaps"] = (S["window"] - S["init"] - S["sweep"] - S["bt"] - S["tail"]).clip(lower=0)
S["outside"] = (S["wall"] - S["window"]).clip(lower=0)
parts = [("init", SPAN_COLORS["init"]), ("sweep", SPAN_COLORS["sweep"]), ("bt", SPAN_COLORS["backtrack"]),
         ("tail", SPAN_COLORS["tail"]), ("gaps", "#76B7B2"), ("outside", "#E0E0E0")]
fig, ax = plt.subplots(figsize=(max(12, len(S) * 0.32), 5))
bottom = np.zeros(len(S)); xs = np.arange(len(S))
for col, c in parts:
    v = (S[col] / S["wall"]).fillna(0).values * 100; ax.bar(xs, v, bottom=bottom, color=c, label=col, width=0.85); bottom += v
ax.set_xticks(xs); ax.set_xticklabels(["%d×%d" % (n, l) for l, n in zip(S.L, S.N)], rotation=90, fontsize=7)
ax.set_ylabel("% of wall"); ax.set_xlabel("records × length")
ax.set_title("where the wall goes: chunk init / sweep / backtrack / tail, gaps between chunks, outside the chunks (parse, CPU-routed records, output, start-up)")
ax.legend(ncol=6, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.32)); savefig(fig, "A_wall_split")
print(A[["L", "N", "wall", "spread_pct", "chunks", "gpu_share", "mcells_per_s", "ms_per_record", "rss", "vram", "util", "cpu_wall", "speedup"]]
      .to_string(index=False, float_format=lambda v: "%.3g" % v))
""")

md(r"""## D. Timeline cases: one run each, everything on one clock

No profiler. The top panel is the binary's own trace: one bar per chunk (init / sweep / backtrack / tail), and one tick per
record when its result reached the output (blue: folded on the GPU, orange: on the cores). Below it, the GPU and the host,
sampled every `SAMPLE_MS`.""")
code(r"""RES.setdefault("timeline", {})
def timeline_run(name, L, N, extra):
    if name in RES["timeline"] and os.path.exists("%s/D_%s.host.csv" % (LOG, name)): return RES["timeline"][name]
    r = run("D_" + name, fasta(L, N), extra, sample=True); RES["timeline"][name] = r; save(); return r

def plot_timeline(name, r):
    base = "%s/D_%s" % (LOG, name)
    g = read_gpu(base + ".gpu.csv", r["_t_launch"], r["_t_sampler"]); h = pd.read_csv(base + ".host.csv")
    rec, ch = read_trace(base)
    off = 0.0
    if ch is not None: off = r["wall"] - float(ch["exit"].max())            # align the last chunk exit with process exit
    elif rec is not None: off = r["wall"] - float(rec["out_t"].max())
    fig, axs = plt.subplots(6, 1, figsize=(15, 17), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1, 1, 1, 1]})
    ax = axs[0]
    if ch is not None:
        for k, c in ch.reset_index(drop=True).iterrows():
            edges = [("init", c["enter"], c["init_t1"]), ("sweep", c["init_t1"], c["sweep_t1"]), ("backtrack", c["sweep_t1"], c["bt_t1"])]
            last = c["enter"]
            for lab, a0, a1 in edges:
                if pd.notna(a0) and pd.notna(a1) and a1 > a0:
                    ax.broken_barh([(a0 + off, a1 - a0)], (k + 0.6, 0.8), color=SPAN_COLORS[lab]); last = a1
            if pd.notna(c["exit"]) and c["exit"] > last:
                ax.broken_barh([(last + off, c["exit"] - last)], (k + 0.6, 0.8), color=SPAN_COLORS["tail"])
        ax.set_ylim(-1.2, len(ch) + 1); ax.set_yticks([-0.5] + list(range(1, len(ch) + 1)))
        ax.set_yticklabels(["records out"] + ["chunk %d (%d rec)" % (i, n) for i, n in enumerate(ch["nrec"])], fontsize=7)
    if rec is not None:
        for route, col in (("gpu", "#4C72B0"), ("cpu", "#DD8452")):
            s = rec[rec.route == route]
            ax.vlines(s["out_t"] + off, -1.0, 0.0, color=col, lw=0.6, alpha=0.7)
    ax.legend(handles=[Patch(color=v, label=k) for k, v in SPAN_COLORS.items()] +
              [Patch(color="#4C72B0", label="record out (GPU)"), Patch(color="#DD8452", label="record out (cores)")],
              ncol=6, fontsize=8, loc="upper left")
    ax.set_title("%s: %s, wall %s, %d chunk(s)%s" % (name, os.path.basename(r["tag"]), fmt_s(r["wall"]), r["sweeps"],
                 ", device trace ACTIVE" if r.get("dbt_active") else ""))
    if g is not None:
        axs[1].plot(g.t, g["utilization.gpu"], label="GPU util %"); axs[1].plot(g.t, g["utilization.memory"], label="memory-controller util %")
        axs[1].set_ylim(0, 105); axs[1].legend(fontsize=8)
        axs[2].plot(g.t, g["clocks.sm"], label="SM clock (MHz)"); axs[2].plot(g.t, g["clocks.mem"], label="memory clock (MHz)"); axs[2].legend(fontsize=8)
        rc = [c for c in g.columns if "reasons" in c]
        if rc and (g[rc[0]].fillna(0) != 0).any():
            bad = g[g[rc[0]].fillna(0) != 0]; axs[2].scatter(bad.t, bad["clocks.sm"], c="r", s=6, label="clock-event reason set")
            axs[2].legend(fontsize=8)
        axs[3].plot(g.t, g["power.draw"], color="#C44E52", label="power (W)"); a3 = axs[3].twinx()
        a3.plot(g.t, g["temperature.gpu"], color="#937860", label="temperature (°C)"); axs[3].legend(loc="upper left", fontsize=8); a3.legend(loc="upper right", fontsize=8)
        axs[4].plot(g.t, g["memory.used"] / 1024, color="#8172B3"); axs[4].set_ylabel("VRAM used (GB)")
    axs[5].plot(h.t, h.cpu, label="host CPU busy (% of all %d cores)" % NPROC); axs[5].set_ylim(0, 105); a5 = axs[5].twinx()
    a5.plot(h.t, h.rss / 1024, color="#C44E52", label="RNAfold RSS (GB)"); a5.plot(h.t, h.thr / max(1.0, h.thr.max()) * (h.rss.max() / 1024), color="#59A14F", lw=0.8, label="threads (scaled, max %d)" % h.thr.max())
    axs[5].legend(loc="upper left", fontsize=8); a5.legend(loc="upper right", fontsize=8); axs[5].set_xlabel("seconds from launch")
    for a in axs: a.grid(True, alpha=0.3)
    savefig(fig, "D_%s" % name)
    if rec is not None and len(rec):
        fig, ax = plt.subplots(figsize=(10, 3.5))
        s = rec.sort_values("out_t"); ax.step(s["out_t"] + off, np.arange(1, len(s) + 1), where="post")
        ax.set_xlabel("seconds from launch"); ax.set_ylabel("records written"); ax.grid(True, alpha=0.3)
        ax.set_title("%s: output trickle or burst (%d records)" % (name, len(s))); savefig(fig, "D_%s_output" % name)
    print("%s: wall %s | phase timers %s | stage timers %s" % (name, fmt_s(r["wall"]), r.get("phase"), r.get("stage")))

for name, L, N, extra in TIMELINE:
    r = timeline_run(name, L, N, extra)
    plot_timeline(name, r)
base_sha = {}
for name, L, N, extra in TIMELINE:
    base_sha.setdefault((L, N), []).append((name, RES["timeline"][name]["sha"]))
for (L, N), lst in base_sha.items():
    if len({s for _, s in lst}) > 1: print("!! outputs differ between", lst)
    elif len(lst) > 1: print("%d×%d: %s give one output" % (N, L, " and ".join(n for n, _ in lst)))
""")

md(r"""## E. Kernel timeline (Nsight Systems)

Each `TIMELINE` case once more under `nsys profile --trace=cuda --cuda-graph-trace=node` (every kernel inside a CUDA graph
shows individually). Per case: GPU busy by stage over the run, three zoom windows (early / middle / late in the sweep, each
`ZOOM_ROWS` rows wide) and an interactive one, the cost of each stage per sweep row, the kernel, copy and host-API tables,
GPU idle gaps and kernel concurrency.""")
code(r"""def find_nsys():
    c = [shutil.which("nsys")] + sorted(glob.glob("/usr/local/cuda*/bin/nsys")) + sorted(glob.glob("/opt/nvidia/nsight-systems*/*/bin/nsys")) \
        + sorted(glob.glob("/opt/nvidia/nsight-systems*/bin/nsys")) + sorted(glob.glob("/usr/local/cuda*/nsight-systems*/bin/nsys"))
    c = [x for x in c if x and os.path.exists(x)]
    return c[-1] if c else None

def install_nsys():
    ver = re.search(r'VERSION_ID="?([0-9.]+)', open("/etc/os-release").read()).group(1).replace(".", "")
    def pkgs():
        return sh("apt-cache search --names-only nsight-systems | awk '{print $1}'", check=False, quiet=True).stdout.split()
    sh("apt-get -qq update > /dev/null 2>&1", check=False, quiet=True)
    if not pkgs():
        sh("wget -q -O /tmp/ck.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu%s/x86_64/cuda-keyring_1.1-1_all.deb"
           " && dpkg -i /tmp/ck.deb > /dev/null" % ver, check=False, quiet=True)
        lst = "/etc/apt/sources.list.d/nvidia-devtools.list"
        open(lst, "w").write("deb [signed-by=/usr/share/keyrings/cuda-archive-keyring.gpg] "
                             "https://developer.download.nvidia.com/devtools/repos/ubuntu%s/amd64/ /\n" % ver)
        if sh("apt-get -qq update", check=False, quiet=True).returncode != 0:
            os.remove(lst); sh("apt-get -qq update > /dev/null 2>&1", check=False, quiet=True)
    pk = pkgs()
    prefer = (["nsight-systems-cli"] + sorted([p for p in pk if p.startswith("nsight-systems-cli-")], reverse=True)
              + sorted([p for p in pk if p.startswith("cuda-nsight-systems-")], reverse=True)
              + sorted([p for p in pk if p.startswith("nsight-systems-") and not p.startswith("nsight-systems-cli")], reverse=True))
    for p in prefer:
        if p in pk and sh("DEBIAN_FRONTEND=noninteractive apt-get -qq install -y %s > /dev/null 2>&1" % p, check=False, quiet=True).returncode == 0:
            print("installed", p); break
    return find_nsys()

NSYS_BIN = None
if NSYS:
    NSYS_BIN = find_nsys() or install_nsys()
    if NSYS_BIN: print("nsys:", NSYS_BIN, sh("%s --version" % NSYS_BIN, check=False, quiet=True).stdout.strip())
    else: print("!! Nsight Systems could not be installed: section E is SKIPPED (D still stands).")

RES.setdefault("nsys", {})
def nsys_run(name, L, N, extra):
    base = "%s/E_%s" % (NSD, name)
    if name in RES["nsys"] and os.path.exists(base + ".sqlite"): return RES["nsys"][name]
    flags = [["--trace=cuda", "--cuda-graph-trace=node", "--sample=none", "--cpuctxsw=none"],
             ["--trace=cuda", "--cuda-graph-trace=node"], ["--trace=cuda"]]
    for fl in flags:
        for p in glob.glob(base + ".*"): os.remove(p)
        pre = [NSYS_BIN, "profile"] + fl + ["--force-overwrite=true", "--stats=false", "-o", base]
        r = run("E_" + name, fasta(L, N), extra, prefix=pre)
        if os.path.exists(base + ".nsys-rep") and not os.path.exists(base + ".sqlite"):
            sh("%s export --type=sqlite --force-overwrite=true -o %s.sqlite %s.nsys-rep" % (NSYS_BIN, base, base), check=False, quiet=True)
        if r["rc"] == 0 and os.path.exists(base + ".sqlite"):
            r["nsys_flags"] = fl; RES["nsys"][name] = r; save(); return r
        print("  nsys with %s failed (rc %d); retrying with fewer options" % (" ".join(fl), r["rc"]))
    return None

def load_nsys(path):
    con = sqlite3.connect(path)
    tabs = {t for (t,) in con.execute("select name from sqlite_master where type='table'")}
    S = dict(con.execute("select id, value from StringIds")) if "StringIds" in tabs else {}
    def cols(t): return [c[1] for c in con.execute("pragma table_info(%s)" % t)]
    def enum(t):
        if t not in tabs: return {}
        c = cols(t); lab = "label" if "label" in c else "name"
        return {i: v for i, v in con.execute("select id, %s from %s" % (lab, t))}
    parts = []
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tabs:
        c = cols("CUPTI_ACTIVITY_KIND_KERNEL"); nm = "shortName" if "shortName" in c else ("demangledName" if "demangledName" in c else "name")
        k = pd.read_sql("select start, end, streamId, %s as nid from CUPTI_ACTIVITY_KIND_KERNEL" % nm, con)
        k["name"] = k["nid"].map(S).fillna(k["nid"].astype(str)); k["cat"] = k["name"].map(category); k["kind"] = "kernel"
        parts.append(k.drop(columns="nid"))
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tabs:
        m = pd.read_sql("select * from CUPTI_ACTIVITY_KIND_MEMCPY", con)
        ck = enum("ENUM_CUDA_MEMCPY_OPER") or {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP"}
        mk = enum("ENUM_CUDA_MEM_KIND") or {0: "unknown", 1: "pageable", 2: "pinned", 3: "device", 4: "array", 5: "managed"}
        def ckname(v):
            s = str(ck.get(v, v)); s2 = re.sub(r"[^a-z]", "", s.lower())
            return "HtoD" if "htod" in s2 or "hosttodevice" in s2 else "DtoH" if "dtoh" in s2 or "devicetohost" in s2 else \
                   "DtoD" if "dtod" in s2 or "devicetodevice" in s2 else s
        m["dir"] = m["copyKind"].map(ckname)
        m["name"] = "memcpy " + m["dir"]
        m["cat"] = m["name"].where(m["dir"].isin(["HtoD", "DtoH", "DtoD"]), "memcpy other")
        m["src"] = m["srcKind"].map(lambda v: str(mk.get(v, v)).lower()) if "srcKind" in m else ""
        m["dst"] = m["dstKind"].map(lambda v: str(mk.get(v, v)).lower()) if "dstKind" in m else ""
        m["kind"] = "memcpy"
        parts.append(m[["start", "end", "streamId", "name", "cat", "kind", "bytes", "src", "dst", "dir"]])
    if "CUPTI_ACTIVITY_KIND_MEMSET" in tabs:
        z = pd.read_sql("select start, end, streamId from CUPTI_ACTIVITY_KIND_MEMSET", con)
        z["name"] = "memset"; z["cat"] = "memset"; z["kind"] = "memset"; parts.append(z)
    E = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["start", "end", "streamId", "name", "cat", "kind"])
    R = None
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in tabs:
        R = pd.read_sql("select start, end, globalTid, nameId from CUPTI_ACTIVITY_KIND_RUNTIME", con)
        R["name"] = R["nameId"].map(S).fillna("?").str.replace(r"_v\d+$", "", regex=True)
        R["tid"] = R["globalTid"] % (1 << 24)
        def hcat(n):
            if "Synchronize" in n or "WaitEvent" in n or "Query" in n: return "host: sync/wait"
            if "Memcpy" in n or "Memset" in n: return "host: memcpy"
            if "Launch" in n or "Graph" in n: return "host: launch"
            if "Malloc" in n or "Free" in n or "HostAlloc" in n or "HostRegister" in n: return "host: alloc/free"
            return "host: other"
        R["cat"] = R["name"].map(hcat)
    con.close()
    t0 = min([E["start"].min()] + ([R["start"].min()] if R is not None and len(R) else []))
    for df in [E] + ([R] if R is not None else []):
        df["t0"] = (df["start"] - t0) / 1e9; df["t1"] = (df["end"] - t0) / 1e9; df["dur"] = df["t1"] - df["t0"]
    return E, R

def busy_hist(t0, t1, edges):
    w = edges[1] - edges[0]; nb = len(edges) - 1; out = np.zeros(nb)
    b0 = np.clip(((t0 - edges[0]) // w).astype(int), 0, nb - 1); b1 = np.clip(((t1 - edges[0]) // w).astype(int), 0, nb - 1)
    same = b0 == b1
    np.add.at(out, b0[same], (t1 - t0)[same])
    for s, e, i, j in zip(t0[~same], t1[~same], b0[~same], b1[~same]):
        out[i] += edges[i + 1] - s; out[j] += e - edges[j]
        if j > i + 1: out[i + 1:j] += w
    return out / w

def merged(t0, t1):
    o = np.argsort(t0); s, e = t0[o], t1[o]; ms, me = [s[0]], [e[0]]
    for a, b in zip(s[1:], e[1:]):
        if a <= me[-1]: me[-1] = max(me[-1], b)
        else: ms.append(a); me.append(b)
    return np.array(ms), np.array(me)
print("nsys helpers ready")
""")
code(r"""def analyse(name, L, N, extra):
    r = nsys_run(name, L, N, extra)
    if r is None: print("!! %s: no profile" % name); return
    E, R = load_nsys("%s/E_%s.sqlite" % (NSD, name))
    if E is None or not len(E): print("!! %s: profile has no GPU activity" % name); return
    out = {"profiled_wall": r["wall"], "unprofiled_wall": RES["timeline"].get(name, {}).get("wall")}
    span = E["t1"].max() - E["t0"].min()
    K = E[E.kind == "kernel"]
    order = [c for c in CAT_COLORS if c in set(E["cat"])]

    # 1. stage busy over the whole run
    nb = 600; edges = np.linspace(0, E["t1"].max(), nb + 1); mids = (edges[1:] + edges[:-1]) / 2
    stack = [busy_hist(E[E.cat == c]["t0"].values, E[E.cat == c]["t1"].values, edges) for c in order]
    fig, axs = plt.subplots(2, 1, figsize=(15, 8), sharex=True, gridspec_kw={"height_ratios": [1, 3]})
    base = "%s/E_%s" % (LOG, name); rec, ch = read_trace(base)
    if ch is not None and len(K):
        sweep_k = K[K.cat.isin(["hp/mb + new c", "int_loop", "modular decomposition", "c ring"])]
        off = (sweep_k["t0"].min() if len(sweep_k) else K["t0"].min()) - float(ch["init_t1"].iloc[0])
        for k, c in ch.reset_index(drop=True).iterrows():
            for lab, a0, a1 in (("init", c["enter"], c["init_t1"]), ("sweep", c["init_t1"], c["sweep_t1"]), ("backtrack", c["sweep_t1"], c["bt_t1"])):
                if pd.notna(a0) and pd.notna(a1) and a1 > a0: axs[0].broken_barh([(a0 + off, a1 - a0)], (k + 0.6, 0.8), color=SPAN_COLORS[lab])
        axs[0].set_yticks(range(1, len(ch) + 1)); axs[0].set_yticklabels(["chunk %d" % i for i in range(len(ch))], fontsize=7)
        axs[0].legend(handles=[Patch(color=SPAN_COLORS[k], label=k) for k in ("init", "sweep", "backtrack")], fontsize=8, ncol=3)
        axs[0].set_title("%s: chunk spans (aligned on the first sweep kernel) and GPU activity by stage" % name)
    axs[1].stackplot(mids, stack, labels=order, colors=[CAT_COLORS[c] for c in order], linewidth=0)
    axs[1].set_ylabel("busy (stream-equivalents)"); axs[1].set_xlabel("seconds from the first profiled event")
    axs[1].legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12)); axs[1].grid(True, alpha=0.3)
    savefig(fig, "E_%s_stages" % name)

    # 2. per-row stage cost: rows from the kernel launched once per sweep row
    iters = r.get("iterations", 0); rowk = None
    if iters and len(K):
        cnt = K["name"].value_counts()
        prefer = ["hp_mb_3p_kernel", "new_c_kernel", "md_close_row_kernel", "modular_decomposition_kernel",
                  "md_sparse_cell_kernel", "int_loop_warp_kernel", "fml_scan_kernel"]
        exact = [n for n in cnt.index if abs(cnt[n] - iters) <= max(2, 0.02 * iters)]
        rowk = next((p for p in prefer for n in exact if n.startswith(p)), None)
        rowk = next((n for n in exact if rowk and n.startswith(rowk)), exact[0] if exact else None)
    out["row_kernel"] = rowk; out["iterations"] = iters
    rowp = None
    if rowk:
        b = np.sort(K[K.name == rowk]["t0"].values)
        rowp = float(np.median(np.diff(b)))
        idx = np.searchsorted(b, E["t0"].values, side="right") - 1
        ok = idx >= 0
        P = pd.DataFrame({"row": idx[ok], "cat": E["cat"].values[ok], "dur": E["dur"].values[ok] * 1e3})
        T = P.pivot_table(index="row", columns="cat", values="dur", aggfunc="sum").fillna(0)
        T = T[[c for c in order if c in T.columns]]
        sm = T.rolling(25, min_periods=1, center=True).median()
        period = pd.Series(np.diff(np.append(b, E["t1"].max())) * 1e3)
        brk = np.where(period.values > 20 * np.median(period.values))[0]
        fig, axs = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
        axs[0].stackplot(sm.index, [sm[c] for c in sm.columns], labels=sm.columns, colors=[CAT_COLORS[c] for c in sm.columns], linewidth=0)
        axs[0].set_ylabel("GPU ms per row by stage (rolling median of 25)")
        axs[0].legend(ncol=5, fontsize=8); axs[0].set_title("%s: stage cost per sweep row (rows counted by %s)" % (name, rowk))
        axs[1].plot(period.clip(upper=np.percentile(period, 99.5)).rolling(25, min_periods=1, center=True).median(), color="k", lw=0.8)
        axs[1].set_ylabel("row period (ms, wall)"); axs[1].set_xlabel("sweep row (all chunks, in launch order)")
        for a in axs:
            for x in brk: a.axvline(x, color="r", lw=0.6, alpha=0.6)
            a.grid(True, alpha=0.3)
        savefig(fig, "E_%s_per_row" % name)
        out["row_period_ms_median"] = rowp * 1e3
        out["stage_ms_per_row_median"] = {c: float(T[c].median()) for c in T.columns}

    # 3. zoom windows: early / middle / late in the sweep
    t_first, t_last = K["t0"].min(), K["t1"].max()
    width = ZOOM_ROWS * rowp if rowp else max(0.02, span / 2000)
    lanes_E = sorted(E["streamId"].dropna().unique())
    def gantt(ax, a, b, title):
        w = E[(E.t1 > a) & (E.t0 < b)]; lanes = ["stream %d" % s for s in lanes_E]
        for i, s in enumerate(lanes_E):
            x = w[w.streamId == s]
            for c in order:
                y = x[x.cat == c]
                if len(y): ax.broken_barh(list(zip((y.t0 - a) * 1e3, y.dur * 1e3)), (i - 0.4, 0.8), color=CAT_COLORS[c])
        if R is not None:
            hr = R[(R.t1 > a) & (R.t0 < b)]
            tids = list(hr.groupby("tid")["dur"].sum().sort_values(ascending=False).index[:6])
            for j, t in enumerate(tids):
                y0 = len(lanes) + j; x = hr[hr.tid == t]
                for c in sorted(set(x.cat)):
                    y = x[x.cat == c]; ax.broken_barh(list(zip((y.t0 - a) * 1e3, y.dur * 1e3)), (y0 - 0.4, 0.8), color=CAT_COLORS[c])
                lanes.append("host thread %d" % t)
        ax.set_yticks(range(len(lanes))); ax.set_yticklabels(lanes, fontsize=7); ax.set_xlim(0, (b - a) * 1e3)
        ax.set_title(title, fontsize=9); ax.grid(True, axis="x", alpha=0.3)
    fig, axs = plt.subplots(3, 1, figsize=(15, 12))
    for ax, frac, lab in zip(axs, (0.05, 0.5, 0.9), ("early", "middle", "late")):
        a = t_first + frac * (t_last - t_first); gantt(ax, a, a + width, "%s: %s of the sweep, t = %.3f s, %.1f ms window" % (name, lab, a, width * 1e3))
    axs[-1].set_xlabel("ms into the window")
    fig.legend(handles=[Patch(color=CAT_COLORS[c], label=c) for c in CAT_COLORS if c in set(E["cat"]) | (set(R["cat"]) if R is not None else set())],
               ncol=6, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    savefig(fig, "E_%s_zoom" % name)
    try:
        import plotly.graph_objects as go
        a = t_first + 0.5 * (t_last - t_first); b = a + 2 * width
        w = E[(E.t1 > a) & (E.t0 < b)].head(8000); fig = go.Figure()
        for c in order:
            y = w[w.cat == c]
            if len(y):
                fig.add_trace(go.Bar(base=(y.t0 - a) * 1e3, x=y.dur * 1e3, y=["stream %d" % s for s in y.streamId], orientation="h",
                                     name=c, marker_color=CAT_COLORS[c], hovertext=[f"{n}<br>{d * 1e3:.1f} µs" for n, d in zip(y.name, y.dur)],
                                     hoverinfo="text"))
        if R is not None:
            hr = R[(R.t1 > a) & (R.t0 < b)].head(4000)
            for c in sorted(set(hr.cat)):
                y = hr[hr.cat == c]
                fig.add_trace(go.Bar(base=(y.t0 - a) * 1e3, x=y.dur * 1e3, y=["host %d" % t for t in y.tid], orientation="h", name=c,
                                     marker_color=CAT_COLORS[c], hovertext=[f"{n}<br>{d * 1e3:.1f} µs" for n, d in zip(y.name, y.dur)], hoverinfo="text"))
        fig.update_layout(barmode="overlay", height=500, title="%s: middle of the sweep, %.1f ms (hover for names; drag to zoom)" % (name, 2 * width * 1e3),
                          xaxis_title="ms into the window")
        fig.write_html("%s/E_%s_zoom_interactive.html" % (PLOT, name)); fig.show()
    except Exception as e:
        print("plotly zoom skipped:", e)

    # 4. tables
    ks = K.groupby("name").agg(stage=("cat", "first"), launches=("dur", "size"), total_ms=("dur", lambda v: v.sum() * 1e3),
                               mean_us=("dur", lambda v: v.mean() * 1e6), median_us=("dur", lambda v: v.median() * 1e6),
                               max_us=("dur", lambda v: v.max() * 1e6)).sort_values("total_ms", ascending=False)
    ks["% GPU kernel time"] = 100 * ks["total_ms"] / ks["total_ms"].sum()
    print("\n%s -- kernels (top 25 of %d):" % (name, len(ks))); print(ks.head(25).to_string(float_format=lambda v: "%.3g" % v))
    cs = E.groupby("cat")["dur"].sum().sort_values(ascending=False) * 1e3
    fig, ax = plt.subplots(figsize=(9, 4)); ax.barh(cs.index[::-1], cs.values[::-1], color=[CAT_COLORS.get(c, "#888") for c in cs.index[::-1]])
    ax.set_xlabel("GPU ms (summed over streams)"); ax.set_title("%s: time by stage" % name); ax.grid(True, axis="x", alpha=0.3); savefig(fig, "E_%s_by_stage" % name)
    out["stage_ms"] = {c: float(v) for c, v in cs.items()}
    out["kernels"] = ks.head(40).reset_index().to_dict(orient="records")
    Mc = E[E.kind == "memcpy"]
    if len(Mc):
        mt = Mc.groupby(["dir", "src", "dst"]).agg(copies=("dur", "size"), MB=("bytes", lambda v: v.sum() / 1e6),
                                                  total_ms=("dur", lambda v: v.sum() * 1e3)).reset_index()
        mt["GB/s"] = mt["MB"] / mt["total_ms"]
        print("\n%s -- copies:" % name); print(mt.to_string(index=False, float_format=lambda v: "%.3g" % v))
        out["copies"] = mt.to_dict(orient="records")
    if R is not None and len(R):
        rt = R.groupby("name").agg(calls=("dur", "size"), total_ms=("dur", lambda v: v.sum() * 1e3),
                                   mean_us=("dur", lambda v: v.mean() * 1e6)).sort_values("total_ms", ascending=False)
        print("\n%s -- host CUDA API (top 15):" % name); print(rt.head(15).to_string(float_format=lambda v: "%.3g" % v))
        out["host_api"] = rt.head(25).reset_index().to_dict(orient="records")

    # 5. GPU idle gaps and kernel concurrency
    ms_, me_ = merged(E["t0"].values, E["t1"].values)
    busy = float((me_ - ms_).sum()); window = float(me_.max() - ms_.min()); gaps = ms_[1:] - me_[:-1]
    out.update(gpu_busy_s=busy, gpu_window_s=window, gpu_idle_pct=100 * (1 - busy / window),
               gaps_over_1ms=int((gaps > 1e-3).sum()), idle_in_gaps_over_1ms_s=float(gaps[gaps > 1e-3].sum()))
    ev = np.concatenate([np.c_[K.t0.values, np.ones(len(K))], np.c_[K.t1.values, -np.ones(len(K))]]); ev = ev[np.argsort(ev[:, 0], kind="stable")]
    level = np.cumsum(ev[:, 1]); dt = np.diff(ev[:, 0]); conc = pd.Series(dt, index=level[:-1].astype(int)).groupby(level=0).sum()
    conc = conc[conc.index > 0]; conc = 100 * conc / conc.sum()
    fig, axs = plt.subplots(1, 3, figsize=(16, 4))
    if len(gaps): axs[0].hist(np.log10(np.clip(gaps, 1e-7, None)), bins=60, color="#4C72B0")
    axs[0].set_xlabel("log10 gap between GPU activity (s)"); axs[0].set_ylabel("gaps"); axs[0].set_title("GPU idle gaps")
    idle_frac = 1 - np.clip(busy_hist(ms_, me_, edges), 0, 1)
    axs[1].plot(mids, 100 * idle_frac, lw=0.7); axs[1].set_ylim(0, 105); axs[1].set_xlabel("s"); axs[1].set_ylabel("% idle"); axs[1].set_title("GPU idle over the run")
    axs[2].bar(conc.index, conc.values, color="#55A868"); axs[2].set_xlabel("kernels running at once"); axs[2].set_ylabel("% of kernel-busy time")
    axs[2].set_title("kernel concurrency")
    for a in axs: a.grid(True, alpha=0.3)
    savefig(fig, "E_%s_idle" % name)
    out["concurrency_pct"] = {int(k): float(v) for k, v in conc.items()}
    if out["unprofiled_wall"]:
        out["profiler_overhead_pct"] = 100 * (out["profiled_wall"] / out["unprofiled_wall"] - 1)
    print("\n%s: GPU busy %.2f of %.2f s (%.1f %% idle; %d gaps over 1 ms hold %.2f s); profiled wall %s vs unprofiled %s%s"
          % (name, busy, window, out["gpu_idle_pct"], out["gaps_over_1ms"], out["idle_in_gaps_over_1ms_s"], fmt_s(out["profiled_wall"]),
             fmt_s(out["unprofiled_wall"]) if out["unprofiled_wall"] else "?",
             " (+%.0f %% profiler overhead)" % out["profiler_overhead_pct"] if "profiler_overhead_pct" in out else ""))
    RES.setdefault("nsys_summary", {})[name] = out; save()

if NSYS_BIN:
    for name, L, N, extra in TIMELINE:
        analyse(name, L, N, extra)
""")

md(r"""## F. Summary and the results zip""")
code(r"""print("tree:", RES["machine"]["tree"]); print("GPU:", RES["machine"]["gpu"], "|", RES["machine"]["nproc"], "cores")
try:
    print("\nA -- median wall (s), rows = records, columns = length:")
    print(piv("wall").to_string(float_format=lambda v: "%.3g" % v))
    print("\nB -- speedup over the CPU:"); print(piv("speedup").to_string(float_format=lambda v: "%.3g" % v))
except Exception as e: print("A/B tables unavailable:", e)
ex = RES.get("exact", {})
print("\nexactness: %d cells, %s" % (len(ex), "all byte-identical" if all(ex.values()) else "!! DIFFER: %s" % [k for k, v in ex.items() if not v]))
for name, s in RES.get("nsys_summary", {}).items():
    tot = sum(s.get("stage_ms", {}).values()) or 1
    share = ", ".join("%s %.0f%%" % (c, 100 * v / tot) for c, v in sorted(s.get("stage_ms", {}).items(), key=lambda kv: -kv[1])[:6])
    print("\nE %s: GPU idle %.1f %%; %s; row period %s ms (by %s)" % (name, s.get("gpu_idle_pct", float("nan")), share,
          "%.3f" % s["row_period_ms_median"] if "row_period_ms_median" in s else "?", s.get("row_kernel")))
warn = [k for k, r in RES.get("grid", {}).items() if r["rc"] != 0] + [k for k, r in RES.get("cpu", {}).items() if r.get("bad")]
print("\nwarnings:", warn if warn else "none")
save()

z = "/content/performance_checks.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(RES_PATH, "perf.json")
    for root in (PLOT, LOG):
        for f in sorted(os.listdir(root)):
            p = os.path.join(root, f)
            if f.endswith(".out") and os.path.getsize(p) > 1 << 20: continue     # shas are in perf.json
            zf.write(p, os.path.join(os.path.basename(root), f))
    for f in sorted(glob.glob(NSD + "/*.nsys-rep")):
        if os.path.getsize(f) < 200 << 20: zf.write(f, "nsys/" + os.path.basename(f))
    if os.path.exists(BUILD_LOG): zf.write(BUILD_LOG, "build.log")
print("%s: %.1f MB" % (z, os.path.getsize(z) / 1e6))
try:
    from google.colab import files; files.download(z)
except Exception:
    print("take it from the Files pane")
""")

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
      "cells": []}
for i, (t, s) in enumerate(cells):
    c = {"cell_type": t, "metadata": {}, "source": s.strip("\n").splitlines(True), "id": "c%02d" % i}
    if t == "code": c.update(outputs=[], execution_count=None)
    nb["cells"].append(c)
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), indent=1)
for t, s in cells:
    if t == "code": compile(s, "<cell>", "exec")
print("wrote %s: %d cells, all code cells compile" % (sys.argv[1], len(cells)))
