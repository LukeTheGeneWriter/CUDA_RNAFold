#!/bin/bash
# Stand up a build directly from the ViennaRNA git tree (not a release tarball).
#
# Upstream's git tracks Makefile.am but NOT configure, Makefile.in, or the
# gengetopt-generated src/bin/*_cmdl.[ch] -- it ships autogen.sh instead. So a
# git-tree build needs a developer toolchain the tarball build does not:
#
#   autoconf automake libtool  (autoreconf -vi -I config)
#   gengetopt                  (25 .ggo files -> src/bin/*_cmdl.c, untracked)
#   help2man                   (man pages)
#   makeinfo / texinfo         (man/RNAlib.info; the tarball ships it prebuilt)
#   doxygen                    (see below -- needed EVEN WITH --without-doc)
#   check                      (the C unit test suite; without it `make check`
#                               silently drops 43 tests and still says PASS)
#
# The doxygen requirement is an upstream build defect rather than a real
# dependency. Passing --without-doc still leaves WITH_REFERENCE_MANUAL true in
# config.status, and doc/doxygen/Makefile.am puts
#
#     noinst_DATA = $(REFERENCE_MANUAL_FILES_XML)      # = xml/*
#
# OUTSIDE the `if WITH_REFERENCE_MANUAL_BUILD` guard that owns the only rule
# able to produce those files. The release tarball ships doc/doxygen/xml, so
# the demand is already satisfied there and the defect is invisible; from git
# with no doxygen installed, `make` stops with
#   "No rule to make target 'xml/*', needed by 'all-am'".
# Installing doxygen is the least invasive workaround -- it leaves the tree
# pristine -- so that is what this script requires.
#
# Usage: standup_git_build.sh [clone-dir] [--fresh]
#   --fresh  re-run autogen.sh and configure even if they have already run
set -u
export PATH="$HOME/miniforge3/bin:$PATH"

D=${1:-$HOME/port27git}
FRESH=${2:-}

cd "$D" || { echo "no tree at $D" >&2; exit 2; }

echo "###### tree: $D  @  $(git log --oneline -1)"

missing=0
for t in autoconf automake libtoolize gengetopt help2man makeinfo doxygen make gcc; do
  command -v "$t" >/dev/null || { echo "MISSING: $t"; missing=1; }
done
[ $missing -eq 0 ] || { echo "install the missing tools first" >&2; exit 2; }

# The bundled third-party sources ship as tarballs in the tree and configure
# refuses to proceed until they are unpacked. The release tarball ships them
# already unpacked, so this step only exists for a git-tree build.
for t in src/dlib-*.tar.gz src/dlib-*.tar.bz2 src/libsvm-*.tar.gz; do   # dlib is .tar.gz from v2.8.0, .tar.bz2 before
  [ -f "$t" ] || continue
  d=$(basename "$t" | sed -e 's/\.tar\.bz2$//' -e 's/\.tar\.gz$//')
  if [ ! -d "src/$d" ]; then
    echo "###### unpacking $t"
    case "$t" in
      *.bz2) tar -xjf "$t" -C src/ ;;
      *.gz)  tar -xzf "$t" -C src/ ;;
    esac
  fi
done

if [ ! -f configure ] || [ "$FRESH" = "--fresh" ]; then
  echo "###### autogen.sh (autoreconf -vi -I config)"
  ./autogen.sh > "$D/autogen.log" 2>&1
  rc=$?
  echo "autogen exit=$rc"
  [ $rc -eq 0 ] || { tail -25 "$D/autogen.log"; exit 2; }
fi

if [ ! -f config.status ] || [ "$FRESH" = "--fresh" ]; then
  echo "###### configure"
  # The same exclusions Phase 0 used: RNAforester's bundled g2 needs X11 headers
  # this machine does not have, and the bindings/docs are not on the MFE path.
  # PYTHON3 is passed explicitly even though the bindings are off. Without it,
  # --without-python leaves $(PYTHON3) EMPTY while doc/source/man/Makefile.am:38
  # still expands
  #     $(man2rst_verbose)$(PYTHON3) ../../man2rst.py -i $< -o $@
  # so make tries to execute man2rst.py directly. It is tracked mode 100644, so
  # that fails with "Permission denied" (exit 126) on every one of the 25 pages.
  # Invisible from the release tarball, which ships the generated .rst files.
  ./configure \
      --without-python --without-perl --without-swig --without-doc \
      --without-rnaxplorer --without-forester --without-kinfold \
      --without-rnalocmin \
      --enable-asserts \
      PYTHON3="$(command -v python3)" \
      > "$D/configure.log" 2>&1
  rc=$?
  echo "configure exit=$rc"
  [ $rc -eq 0 ] || { tail -30 "$D/configure.log"; exit 2; }
fi

# The C unit tests are the ones that silently vanish; confirm they are ON.
echo "###### unit test support"
grep -E 'check (not found|found)|Unit tests' "$D/configure.log" | tail -3
grep -n 'WITH_CHECK_TRUE' config.status | head -2

# Flag provenance, because it is NOT the same as the tarball tree's and that
# invalidates any timing compared across the two:
#   ~/vrna27 (tarball)  CFLAGS = conda's environment flags, -O2 with
#                                -march=nocona -mtune=haswell -ffunction-sections
#   here    (git)       CFLAGS = autoconf's default "-g -O2"
# Same -O2, but -g alone accounts for the 7.4 MB binary against the tarball's
# 2.1 MB. Output is byte-identical between them (tools/verify_ref_md.sh, 6/6),
# so this is a performance-comparability issue, not a correctness one.
# NDEBUG is still defined nowhere in either build -- every assert() in the tree
# is live, which the plan's item I1 measured at 17.1% on the CUDA path.
echo "###### build flags"
grep -m1 '^S\["CFLAGS"\]=' config.status | cut -c1-120

echo "###### make"
make -j8 > "$D/make.log" 2>&1
rc=$?
echo "make exit=$rc"
[ $rc -eq 0 ] || { grep -iE '\berror\b' "$D/make.log" | head -20; exit 2; }

# Stale-binary guard. The point is not that RNAfold is NEW, it is that RNAfold
# is not OLDER than the sources it was built from -- a guard that fires on every
# no-op rebuild trains you to ignore it.
newest_src=$(find src -name '*.c' -o -name '*.h' -o -name '*.cu' -o -name '*.inc' 2>/dev/null \
             | xargs ls -t 2>/dev/null | head -1)
if [ -n "$newest_src" ] && [ "$newest_src" -nt src/bin/RNAfold ]; then
  echo "STALE: src/bin/RNAfold is OLDER than $newest_src -- the link did not happen" >&2
  exit 2
fi
printf '     RNAfold %s, newest source %s -- not stale\n' \
       "$(date -r src/bin/RNAfold +%H:%M:%S)" \
       "$(date -r "$newest_src" +%H:%M:%S 2>/dev/null)"

echo "###### make check"
make check > "$D/check.log" 2>&1
echo "make check exit=$?"
grep -E '^# (TOTAL|PASS|FAIL|SKIP|XFAIL|XPASS|ERROR)' "$D/check.log"
echo
echo "NOTE: the total must be 130 -- upstream's 126 plus the FOUR checks in the"
echo "      mfe_engine suite. Under config/tap-driver.sh each #test is counted"
echo "      individually, so adding one .ts adds its check count, not 1."
echo "      A summary that says PASS with a much smaller total means check was"
echo "      not found and all 43 C unit tests were dropped -- docs/archive/PORT_PHASE0.md 0a."
echo "      A suite reported as ERROR 'missing test plan' is passing but not"
echo "      emitting TAP: it needs a #main-pre block with srunner_set_tap()."
