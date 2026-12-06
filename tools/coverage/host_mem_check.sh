#!/bin/bash
# Host-memory bar: peak host RSS must not grow with the number of chunks when two or more
# backtrack workers run. The same input is folded once (7 chunks) and four times over (28 chunks)
# with 4 workers and the int16 fML fetch forced on; the 28-chunk run may peak at most LIMIT_MB
# above the 7-chunk one. RNA_FML_STAGE_NEGCTL=1 leaks the staging buffers as the old per-thread
# buffer did and must break the bar. usage: TREE=<build> [W=<workdir>] [COV_FIX=<fixtures>] host_mem_check.sh
R=${TREE:?set TREE}/src/bin/RNAfold; T=${COV_FIX:-$(cd "$(dirname "$0")/../.." && pwd)/tests/fixtures}
W=${W:-$(mktemp -d)}; rm -rf $W; mkdir -p $W; cd $W
LIMIT_MB=${LIMIT_MB:-200}
cat $T/A_longseq_smallbatch.fa > x1.fa; for i in 1 2 3 4; do cat $T/A_longseq_smallbatch.fa; done > x4.fa
run() { # name fasta negctl
  env RNA_FML_INT16=1 RNA_GPU_CHUNK_CELLS=20000000 RNA_BACKTRACK_THREADS=4 RNA_FML_STAGE_NEGCTL=$3 \
      /usr/bin/time -f "%M" -o $1.rss $R --noPS < $2 > $1.out 2> $1.err; echo $? > $1.rc
}
run x1 x1.fa 0; run x4 x4.fa 0; run neg x4.fa 1
RNA_GPU=0 $R --noPS -j < x1.fa > cpu1.out 2> cpu.err; cat cpu1.out cpu1.out cpu1.out cpu1.out > cpu.out   # CPU route, once, all cores
mb() { echo $(( $(cat $1.rss) / 1024 )); }
chunks() { grep -c "init_gpu(" $1.err; }
bad=0
g=$(( $(mb x4) - $(mb x1) )); gn=$(( $(mb neg) - $(mb x1) ))
printf "1x: %d MB, %d chunks | 4x: %d MB, %d chunks, growth %d MB | negctl: growth %d MB | limit %d MB\n" \
       $(mb x1) $(chunks x1) $(mb x4) $(chunks x4) $g $(mb neg) $LIMIT_MB | sed "s/negctl: growth [0-9]* MB/negctl: growth $gn MB/"
[ "$(cat x1.rc)$(cat x4.rc)" = 00 ] || { echo "FAIL: a run exited non-zero"; bad=$((bad+1)); }
[ $(chunks x4) -ge $(( 3 * $(chunks x1) )) ] && [ $(chunks x1) -ge 2 ] || { echo "FAIL: not multi-chunk, the bar measured nothing"; bad=$((bad+1)); }
grep -q "16-bit offsets" x4.err || { echo "FAIL: the int16 fML fetch did not run"; bad=$((bad+1)); }
{ cmp -s x1.out cpu1.out && cmp -s x4.out cpu.out; } || { echo "FAIL: output differs from the CPU route"; bad=$((bad+1)); }
[ $g -le $LIMIT_MB ] || { echo "FAIL: host memory grew $g MB with the chunk count"; bad=$((bad+1)); }
grep -q "RNA_FML_STAGE_NEGCTL=1" neg.err && [ $gn -gt $LIMIT_MB ] || { echo "FAIL: negative control DOES-NOT-BITE"; bad=$((bad+1)); }
echo "FAILURES: $bad"; exit $bad
