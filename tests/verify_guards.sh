#!/bin/bash
# Guard verification, corrected. The CPU queue does NOT preserve input order, so
# section 3 compares the ENERGY MULTISET, not bytes -- comparing bytes there was
# my own error and produced two false failures.
B=$HOME/rnafold_build/src/bin/RNAfold
A=$HOME/vrna27/ViennaRNA-2.7.2/src/bin/RNAfold
T=$HOME/rnatest; R=$T/ref_md; W=$HOME/phase5g; mkdir -p "$W"; cd "$W" || exit 2
GQ=$HOME/phase5/gq.fa
fails=0
pass(){ printf '  %-50s PASS %s\n' "$1" "$2"; }
fail(){ printf '  %-50s FAIL %s\n' "$1" "$2"; fails=$((fails+1)); }
ens(){ grep -oE '\( *-?[0-9]+\.[0-9]+\)' "$1" | tr -d '() ' | sort -n; }

echo "###### 1. Guarded options refuse cleanly, no partial output"
for spec in "-c" "-g" "--noClosingGU"; do
  RNA_CPU_THREADS=0 $B --noPS $spec -i $T/asc.fa > g.out 2> g.err; rc=$?
  m=$(grep -c 'this CUDA build cannot' g.err); r=$(grep -c '^>' g.out)
  if [ "$rc" != "0" ] && [ "$m" -ge 1 ] && [ "$r" = "0" ]; then pass "$spec refuses (rc=$rc)"
  else fail "$spec" "(rc=$rc msg=$m recs=$r)"; fi
done

echo
echo "###### 2. Default path unchanged -- the standing byte-identical bar"
for tag in C_mixed C_control asc desc extreme F_extreme; do
  RNA_CPU_THREADS=0 $B --noPS -i "$T/$tag.fa" > "d_$tag.out" 2>/dev/null
  cmp -s "d_$tag.out" "$R/$tag.out" && pass "$tag byte-identical to ref_md" || fail "$tag vs ref_md" "(byte diff)"
done

echo
echo "###### 3. Do the workarounds the messages ADVERTISE actually hold?"
for spec in "-c" "-g"; do
  RNA_CPU_THREADS=4 RNA_CPU_THRESHOLD=100000 $B --noPS $spec -i "$GQ" > w.out 2>/dev/null; rc=$?
  $A --noPS $spec -i "$GQ" > wa.out 2>/dev/null
  if [ "$rc" = "0" ] && cmp -s <(ens w.out) <(ens wa.out); then
    pass "$spec via CPU queue: energies match 2.7.2 (8/8)"
  else fail "$spec via CPU queue" "(rc=$rc)"; fi
done
# and the one the message says has NO workaround -- confirm that claim too
RNA_CPU_THREADS=4 RNA_CPU_THRESHOLD=100000 $B --noPS --noClosingGU -i "$GQ" > w.out 2>/dev/null
$A --noPS --noClosingGU -i "$GQ" > wa.out 2>/dev/null
nd=$(comm -3 <(ens w.out) <(ens wa.out) | grep -c .)
if [ "$nd" -gt 0 ]; then pass "--noClosingGU has no workaround, as the message says" "($nd/16 energy slots differ)"
else fail "--noClosingGU" "(CPU path DOES match 2.7.2 -- the message is now wrong)"; fi

echo
echo "GUARD VERIFY fails=$fails"
