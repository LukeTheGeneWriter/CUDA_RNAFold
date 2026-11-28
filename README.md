[![GitHub release](https://img.shields.io/github/release/ViennaRNA/ViennaRNA.svg)](https://www.tbi.univie.ac.at/RNA/#download)
[![Build Status](https://github.com/ViennaRNA/ViennaRNA/actions/workflows/release.yaml/badge.svg)](https://github.com/ViennaRNA/ViennaRNA/actions)
[![Github All Releases](https://img.shields.io/github/downloads/ViennaRNA/ViennaRNA/total.svg)](https://github.com/ViennaRNA/ViennaRNA/releases)
[![Conda](https://img.shields.io/conda/v/bioconda/viennarna.svg)](https://anaconda.org/bioconda/viennarna)
[![Conda Downloads](https://img.shields.io/conda/dn/bioconda/viennarna.svg)](https://anaconda.org/bioconda/viennarna)
[![AUR](https://img.shields.io/aur/version/viennarna.svg)](https://aur.archlinux.org/packages/viennarna/)

# ViennaRNA Package

A C code library and several stand-alone programs for the prediction and comparison of RNA secondary structures.

Amongst other things, our implementations allow you to:

- predict minimum free energy secondary structures
- calculate the partition function for the ensemble of structures
- compute various equilibrium probabilities
- calculate suboptimal structures in a given energy range
- compute local structures in long sequences
- predict consensus secondary structures from a multiple sequence alignment
- predict melting curves
- search for sequences folding into a given structure
- compare two secondary structures 
- predict interactions between multiple RNA molecules

The package includes `Perl 5` and `Python` modules that give access to almost
all functions of the C library from within the respective scripting languages.

There is also a set of programs for analyzing sequence and distance
data using split decomposition, statistical geometry, and cluster methods.
They are not maintained any more and not built by default.

The code very rarely uses static arrays, and all programs should work for 
sequences up to a length of 32,700 (if you have huge amounts of memory that
is).

See the [NEWS][file_news] and [CHANGELOG.md][file_changelog] files for changes between versions.

----

## Table of Contents
1. [Availability](#availability)
2. [Documentation](#documentation)
3. [Installation](#installation)
4. [Configuration](#configuration)
5. [Executable Programs](#executable-programs)
6. [Energy Parameters](#energy-parameters)
7. [References](#references)
8. [License](#license)
9. [Contact](#contact)

----

## Availability

The most recent source code should always be available through the
[official ViennaRNA website][vrna_website] and through
[github][vrna_github].

----

## Documentation

Executable programs shipped with the ViennaRNA Package are documented by
corresponding man pages, use e.g.:
```
man RNAfold
```
in a UNIX terminal to obtain the documentation for the `RNAfold` program.
HTML translations of all man pages can be found at [our official homepage][vrna_website_manpages].

We maintain a reference manual describing the `RNAlib` API that is automatically
generated with [doxygen][doxygen_website]. The HTML version of this reference
manual is available at [our official website][vrna_refman_website] and at
[ReadTheDocs][vrna_rtfm].

----

## Installation

For best portability the ViennaRNA package uses the GNU autoconf and automake
tools. The instructions below are for installing the ViennaRNA package from
source.

*See the file [INSTALL][file_install] for a more detailed description of the build
and installation process.*

### Quick Start on Ubuntu, Debian or WSL (from this git repository)

One command installs the prerequisites, a CUDA toolkit if an NVIDIA GPU is visible, builds,
and checks that the GPU's answer equals the CPU's:
```
git clone --branch Lukes_Flow_Batching https://github.com/lukethegenewriter/CUDA_RNAFold.git
cd CUDA_RNAFold
tools/setup_ubuntu.sh --install
```
It asks before installing packages (`--yes` skips the question), keeps every log in
`setup-logs/`, and stops with a sentence saying what to do if something is missing.
`--no-cuda` builds CPU-only; `--prefix DIR` installs somewhere other than `/usr/local`.
Under **WSL** the GPU driver comes from Windows: install NVIDIA's Windows driver, and never a
Linux driver inside WSL. The script installs the CUDA *toolkit* only, choosing the newest
version your driver supports.

### Quick Start

Usually you'll simply unpack the distribution tarball, configure and make:
```
tar -zxvf ViennaRNA-2.8.0.tar.gz
cd ViennaRNA-2.8.0
./configure
make
sudo make install
```

### User-dir Installation
If you do not have root privileges on your computer, you might want to install
the ViennaRNA Package to a location where you actually have write access to.
Use the `--prefix` option to set the installation prefix like so:
```
./configure --prefix=/home/username/ViennaRNA
make install
```

This will install everything into a new directory `ViennaRNA` directly into
the home directory of user `username`.

*Note, that the actual install destination paths are listed at the end
of the `./configure` output.*

### Install from git repository

If you attempt to build and install from our git repository, you need to
perform some additional steps __before__ actually running the `./configure`
script:

1. Unpack the `libsvm` archive to allow for SVM Z-score regression with the
   program `RNALfold`:
```
cd src
tar -xzf libsvm-3.37.tar.gz
cd ..
```

2. Unpack the `dlib` archive to allow for concentration dependency computations with the
   program `RNAmultifold`:
```
cd src
tar -xzf dlib-20.0.1.tar.gz
cd ..
```

3. Install the autotools toolchain and the additional maintainer tools
   `gengetopt`, `help2man`,`flex`,`xxd`, and `swig` if necessary. For
   instance, in Debian based distributions, the following packages need
   to be installed:
    - `build-essential` (basic build tools, such as compiler, linker, etc.)
    - `autoconf`, `automake`, `libtool`, `pkg-config` (autotools toolchain)
    - `gengetopt` (to generate command line parameter parsers)
    - `help2man` (to generate the man pages) 
    - `bison` and `flex`` (to generate sources for RNAforester)
    - `vim-common` (for the `xxd` program)
    - `swig` **>= 4.3** (to generate the scripting language interfaces; Ubuntu 24.04's
      apt has 4.2.0, so use `pipx install swig` there, or the configure summary will say
      `Python 3.x : no`)
    - `liblapacke-dev` (for `RNAxplorer`)
    - `liblapack-dev`  (for `RNAxplorer`)
    - A fortran compiler, e.g. `gfortran` (for `RNAxplorer`)
    - `texinfo` and `doxygen` (a git checkout builds `RNAlib.info` and needs doxygen
      even with `--without-doc`; the release tarball ships both outputs prebuilt)
    - `python3-dev` (for the Python interface)

   `tools/setup_ubuntu.sh` installs all of these (see the Quick Start above).

4. Finally, run the autoconf/automake toolchain:
```
autoreconf -i
```

After that, you can compile and install the ViennaRNA Package as if obtained
from the distribution tarball.


### Binary packages
Binary packages for several Linux-based platforms, Microsoft Windows, and
Mac OS X are available at [our official website][vrna_website_packages].

### Bioconda
Installation is also possible through [bioconda][bioconda_website].
After successfully setting up the bioconda channels
```
conda config --add channels defaults
conda config --add channels bioconda
conda config --add channels conda-forge
conda config --set channel_priority strict
```
you can install the [viennarna bioconda package][vrna_bioconda_website]
through
```
conda install viennarna
```


### Python interface only
The Python 3 interface for the ViennaRNA Package library is
[available at PyPI][vrna_pypi_website] and can
be installed independently using Python's `pip`:
```
python -m pip install viennarna
```

#### Building a Python 3 sdist or wheel package
Our source tree allows for building/installing the Python 3
interface separately. For that, we provide the necessary packaging
files `pyproject.toml`, `setup.cfg`, `setup.py` and `MANIFEST.in`.

These files are created by our `autoconf` toolchain after a run
of `./configure`. Particular default compile-time features may be
(de-)activated by setting the corresponding boolean flags in
`setup.cfg`. See below for additional steps when building the
Python interface from a clean git clone.

Running
```
python -m build
```
will then create a source distribution (`sdist`) and a binary
package (`wheel`) in the `dist/` directory. These files can be
easily installed via Python's `pip`.

#### Howto prepare the Python 3 sdist/wheel build from git repository
If you are about to create the Python interface from a fresh
clone of our git repository, you require additional steps after
running `./configure` as described above. In particular, some
autogenerated static files that are compiled into RNAlib must
be generated. To do so, run
```
cd src/ViennaRNA/static
make
cd ../../..
```

Additionally, if building the reference manual is not explicitly
turned off, the Python interface requires docstrings to be generated.
They are taken from the doxygen xml output which can be created by
```
cd doc
make refman-html
cd ..
```

Finally, the swig wrapper must be build using
```
cd interfaces/Python
make RNA/RNA.py
cd ../..
```

After these steps, the Python sdist and wheel packages can
be build as usual.

----

## Configuration

This release includes the `RNAforester`, `Kinfold`, `Kinwalker`, `RNAlocmin`,
and `RNAxplorer` programs, which can also be obtained as independent packages.
Running `./configure` in the ViennaRNA directory will configure these packages
as well.
However, for detailed information and compile time options, see the README and
INSTALL files in the respective subdirectories.

A comprehensive description of configure options is available at our
[reference manual][vrna_refman_config].

See also
```
./configure --help
```
for a complete list of all `./configure` options and important environment
variables.

### GPU acceleration

The MFE matrix fill (`RNAfold`) has a CUDA backend. **It needs nothing from you.**
`./configure` looks for a CUDA toolkit, works out which compute capabilities to
build for, and enables the backend if it can; if it cannot, you get the ordinary
CPU-only library, exactly as before. Either way `./configure && make && sudo make
install` is all there is to it, and the configure summary says which you got:

```
GPU Acceleration
----------------
  * CUDA backend              : yes
      - nvcc                  : /usr/local/cuda/bin/nvcc (release 12.4)
      - host compiler          : gcc
      - compute capabilities  : 86 +PTX (detected from the local device)
```

`nvcc` is looked for on `PATH`, then under `CUDA_HOME`, `CUDA_PATH`,
`CUDAToolkit_ROOT` and `CONDA_PREFIX`, then in `/usr/local/cuda*` and `/opt/cuda*`
(newest first). If yours is somewhere else:

```
./configure --with-cuda-prefix=/path/to/cuda
```

Architectures are chosen for you. If a GPU is visible at configure time, the build
targets exactly its compute capability, which keeps the build fast; otherwise it
targets every capability your toolkit supports, which is what you want when the
machine you build on is not the machine you run on. PTX is always emitted as well,
so a newer GPU still works. To override:

```
./configure --with-cuda-arch=80,90        # explicit list
./configure --with-cuda-arch=native       # let nvcc decide
```

To insist, or to refuse:

```
./configure --enable-cuda     # fail if the backend cannot be built
./configure --disable-cuda    # do not build it, do not look
```

`--enable-cuda` is a demand, not a hint: if the toolkit is missing or broken,
configure stops rather than quietly handing you a CPU-only build.

At run time, `RNAfold` uses the GPU when one is present and the run's options are
supported, and prints one line to stderr saying so. It decides per batch whether
the work is worth the device, measuring the cost of reaching the GPU and accounting
for how many cores it would otherwise fold on (`-j`), so small inputs are not made
slower. Nothing needs to be configured for that either.

With the default prefix (`/usr/local`), `sudo make install` puts the Python module where
Python looks, and `import RNA` works with nothing set. (Upstream 2.7.2 installs it to
`/usr/local/local/lib/…` on Debian and Ubuntu, which Python does not search; this tree
fixes that.) If you install with `--prefix`, the configure summary's *Install Directories*
section says whether the module will be on Python's path, and if not, prints the line to
add, for example:

```
export PYTHONPATH=$PREFIX/local/lib/pythonX.Y/dist-packages
```

On Debian-family systems that is the `local` scheme's directory, not
`$PREFIX/lib/pythonX.Y/site-packages`. (Verified 2026-09-28 on Ubuntu with Python 3.14 —
see PORT_INSTALL_VERIFIED.md.)

To get stock CPU behaviour from an accelerated build for one run, without
reconfiguring:

```
RNA_GPU=0 RNAfold < input.fa
```

That is also how the accelerator is tested: the same binary folds the same input
with and without the GPU, and the two outputs must be identical.

#### From Python

The normal calls use the GPU by default — there is no separate function to learn:

```python
import RNA
RNA.fold(seq)                        # [structure, mfe], folded on the GPU
RNA.fold([seq1, seq2, ...])          # [(structure, mfe), ...] as ONE GPU batch
RNA.fold_compound(seq).mfe()         # [structure, mfe]; backtracking works after it
RNA.fold(seq, cpu_only=True)         # ViennaRNA's own fold, the GPU never touched
RNA.fold_compound(seq).mfe(cpu_only=True)
```

Unlike `RNAfold`, the Python default does not judge whether a small input is worth
the device: every call goes to the GPU unless `cpu_only=True`. A list is where the
GPU pays — fold many sequences in one call rather than one call per sequence. Without
a GPU, without a CUDA build, or for a model the device does not support, the same
calls fold on the CPU and the answer is identical. `RNA.cuda_batches()` counts the
batches the device actually folded, if you need to prove which path ran.

`RNA_GPU=0` keeps every call on the CPU, as it does for `RNAfold`. The GPU backend's
diagnostics, which `RNAfold` prints on stderr, are left out from Python unless
`RNA_GPU_VERBOSE=1` is set.

Python takes at most **half** of the machine's RAM, VRAM and threads by default, so a
fold in a notebook leaves the rest of a laptop usable (`RNAfold` defaults to all of it):

```python
RNA.set_budget(ram="quarter", vram=2000, threads="full")   # MB, a count, or a fraction
RNA.fold(seqs, ram="threequarter")                         # for this call only
RNA.budget()                                               # what is in force
```

A budget only lowers the ceiling; answers never depend on it. The environment
variables `RNA_RAM_BUDGET`, `RNA_VRAM_BUDGET` and `RNA_THREAD_BUDGET` (below) set the
same from outside, and `set_budget()` overrides them.

#### Run-time settings

None of these is needed; the defaults are what was measured fastest. Answers never
depend on them: every setting below folds byte-identical output, except
`RNA_ENGINE_ALLOW`, which exists to step outside that guarantee.

| Variable | Default | Effect |
|---|---|---|
| `RNA_GPU` | on | `0` folds everything on the CPU (stock behaviour from an accelerated build) |
| `RNA_GPU_VERBOSE` | off | Python only: `1` prints the backend's diagnostics, which `RNAfold` always prints |
| `RNA_BUILD_THREADS` | `auto` (nproc) | threads that build the next chunk's fold compounds; `N` for exactly N |
| `RNA_BACKTRACK_THREADS` | `auto` | threads tracing structures back after a sweep; `0` serial, `N` exactly N |
| `RNA_BUILD_PIPELINE` | auto | build chunk k+1 while k folds, when host memory allows; `0` off, `1` on regardless of memory |
| `RNA_RAM_BUDGET` | `full` (CLI), `half` (Python) | an upper limit on the host memory a run may use: `quarter`, `half`, `threequarter`, `full` of the machine's total RAM, or a number of MB. Still bounded by what is free when each chunk starts; over budget it sheds backtrack workers, then the pipelines, then chunk width. A single record bigger than the budget is folded anyway, with a warning |
| `RNA_VRAM_BUDGET` | `full` (CLI), `half` (Python) | the same for device memory, of the card's total; the CUDA context's own memory is counted against it |
| `RNA_THREAD_BUDGET` | `full` (CLI), `half` (Python) | the same for CPU threads (a fraction of the cores, or a count), shared by the build, backtrack and `-j` pools |
| `RNA_GPU_VRAM_BUDGET_MB` | 85 % of free VRAM | the older MB-only cap, kept as an alias of `RNA_VRAM_BUDGET` |
| `RNA_GPU_CHUNK` | `0` | at most N records per chunk; `0` lets the memory budget decide |
| `RNA_FML_INT16` | auto | stores the fML triangle as 16-bit offsets where that pays (the dense md, or a chunk that would not fit in VRAM as int32); `0` int32, `1` int16, and an error where it cannot apply (e.g. `--noLP`) |
| `RNA_MD_SPARSE` | on | the sparse multiloop decomposition; `0` restores the dense one |
| `RNA_CPU_SLICE` | off | with `-j`, `1` holds some records of each chunk back for the CPU pool while the GPU folds the rest |
| `RNA_CPU_SLICE_CAP` | `33` | the most of a chunk, in percent (0–90), that `RNA_CPU_SLICE` may hold back |
| `RNA_BT_PIPELINE` | off | `1` traces chunk k's structures while chunk k+1 sweeps (opt-in until measured on an A100) |
| `RNA_DEVICE_BT` | off | `1` traces structures on the GPU instead of the host threads (opt-in until measured on an A100); options the device trace cannot reproduce are refused per chunk with a `REFUSED` line and traced on the host. `verify` runs both traces on every record and stops on the first disagreement |
| `RNA_ENGINE_ALLOW` | unset | comma-separated engine ids to run on the GPU although the routing guard declines them; for measurement only, **answers from such a run are not trusted** |

Variables for verification, diagnostics and tuning on new hardware are listed in
[TESTING_KNOBS.md](TESTING_KNOBS.md). Variables retired with the code they controlled
are ignored, and the GPU backend says so on stderr when one is set.

----

## Executable Programs

The ViennaRNA Package includes the following executable programs:

| Program         | Description                                                                                                               |
| --------------- | :-------------------------------------------------------------------------------------------------------------------------|
| `RNA2Dfold`     | Compute MFE structure, partition function and representative sample structures of k,l neighborhoods                       |
| `RNAaliduplex`  | Predict conserved RNA-RNA interactions between two alignments                                                             |
| `RNAalifold`    | Calculate secondary structures for a set of aligned RNA sequences                                                         |
| `RNAcofold`     | Calculate secondary structures of two RNAs with dimerization                                                              |
| `RNAdistance`   | Calculate distances between RNA secondary structures                                                                      |
| `RNAdos`        | Compute the density of states for the conformation space of a given RNA sequence                                          |
| `RNAduplex`     | Compute the structure upon hybridization of two RNA strands                                                               |
| `RNAeval`       | Evaluate free energy of RNA sequences with given secondary structure                                                      |
| `RNAfold`       | Calculate minimum free energy secondary structures and partition function of RNAs                                         |
| `RNAheat`       | Calculate the specific heat (melting curve) of an RNA sequence                                                            |
| `RNAinverse`    | Find RNA sequences with given secondary structure (sequence design)                                                       |
| `RNALalifold`   | Calculate locally stable secondary structures for a set of aligned RNAs                                                   |
| `RNALfold`      | Calculate locally stable secondary structures of long RNAs                                                                |
| `RNAmultifold`  | Compute secondary structures and probabilities for multiple interacting RNAs                                              |
| `RNApaln`       | RNA alignment based on sequence base pairing propensities                                                                 |
| `RNApdist`      | Calculate distances between thermodynamic RNA secondary structures ensembles                                              |
| `RNAparconv`    | Convert energy parameter files from ViennaRNA 1.8 to 2.0 format                                                           |
| `RNAPKplex`     | Predict RNA secondary structures including pseudoknots                                                                    |
| `RNAplex`       | Find targets of a query RNA                                                                                               |
| `RNAplfold`     | Calculate average pair probabilities for locally stable secondary structures                                              |
| `RNAplot`       | Draw RNA Secondary Structures in PostScript, SVG, or GML                                                                  |
| `RNApvmin`      | Calculate a perturbation vector that minimizes discripancies between predicted and observed pairing probabilities         |
| `RNAsnoop`      | Find targets of a query H/ACA snoRNA                                                                                      |
| `RNAsubopt`     | Calculate suboptimal secondary structures of RNAs                                                                         |
| `RNAup`         | Calculate the thermodynamics of RNA-RNA interactions                                                                      |
| `AnalyseSeqs`   | Analyse sequence data                                                                                                     |
| `AnalyseDists`  | Analyse distance matrices                                                                                                 |


A couple of useful utilities can be found in the src/Utils directory.

All executables read from stdin and write to stdout and use command line
switches rather than menus to be easily usable in pipes. For more detailed
information see the man pages. Perl utilities contain POD documentation
that can be read by typing e.g.
```
perldoc relplot.pl
```

Together with this version we also distribute the programs

  * `kinfold`,
  * `RNAforester`,
  * `RNAlocmin`,
  * `RNAxlorer`, and
  * `kinwalker`

See the README files in the respective sub-directories.

----

## References

If you use our software package, you may want to cite the follwing publications:

- [R. Lorenz et al. (2011)][vrna2_paper],
"ViennaRNA Package 2.0", Algorithms for Molecular Biology, 6:26

- [I.L. Hofacker (1994)][vrna_paper],
"Fast folding and comparison of RNA secondary structures",
Monatshefte fuer Chemie, Volume 125, Issue 2, pp 167-188


*Note, that the individual executable programs state their own list of references
in the corresponding man-pages.*

----

## Energy Parameters

### Default Parameters
Since version 2.0.0 the build-in energy parameters, also available as parameter
file [rna_turner2004.par][file_param_rna2004], are taken from:

- [D.H. Mathews et al. (2004)][param2004_paper],
"Incorporating chemical modification constraints into a dynamic programming
algorithm for prediction of RNA secondary structure",
Proc. Natl. Acad. Sci. USA: 101, pp 7287-7292

- [D.H. Turner et al. (2009)][nndb_paper], 
"NNDB: The nearest neighbor parameter database
for predicting stability of nucleic acid secondary structure",
Nucleic Acids Research: 38, pp 280-282.

### Deprecated Parameters
For backward compatibility we also provide energy parameters from Turner et al.
1999 in the file [rna_turner1999.par][file_param_rna1999].

### Trained Parameters
A set of trained RNA energy parameters from Andronescou et al. 2007,
[rna_andronescou2007.par][file_param_andronescu2007], a set of RNA
energy parameters obtained by graft and grow genetic programming from Langdon
et al. 2018, [rna_langdon2018.par][file_param_langdon2018] are
also included.

### DNA Parameters
To predict secondary structures for DNA, we additionally include two DNA
parameter sets:
  * [dna_mathews1999.par][file_param_dna1999] and
  * [dna_mathews2004.par][file_param_dna2004].


### RNA Base Modifications
Since version 2.6.0 several programs received support to predict structures
for sequences with modified bases. The corresponding energy parameters are
incomplete and mostly restricted to base pair stacking. The ViennaRNA package
currently includes paraneter sets for
  * [inosine][file_param_inosine]
  * [pseudouridine][file_param_pseudouridine]
  * [m1Ψ][file_param_m1Ψ]
  * [m5C][file_param_m5C]
  * [m6A][file_param_m6A]
  * [7DA][file_param_7DA]
  * [purine (a.k.a. nebularine)][file_param_purine]
  * [dihydrouridine][file_param_dihydrouridine]

### Paramers Set Availability
Energy parameter files are mostly provided for use with our executable
programs. All parameter sets are compiled-in to our `RNAlib` C-library.
Thus, when building upon our library, either through C/C++ or the
scripting language interface, these data are available through dedicated
functions and as constant strings. See, e.g.
[here][vrna_refman_epars] and [here][vrna_refman_mod_base].

----

## License

Please read the copyright notice in the file [COPYING][file_license]!

If you're a commercial user and find these programs useful, please consider
supporting further developments with a donation.

----

## Contact

We need your feedback! Send your comments, suggestions, and questions to
rna@tbi.univie.ac.at

Ivo Hofacker, Spring 2006


[file_news]: https://github.com/ViennaRNA/ViennaRNA/blob/master/NEWS
[file_changelog]: https://github.com/ViennaRNA/ViennaRNA/blob/master/CHANGELOG.md
[file_install]: https://github.com/ViennaRNA/ViennaRNA/blob/master/INSTALL
[file_license]: https://github.com/ViennaRNA/ViennaRNA/blob/master/COPYING
[file_param_rna2004]: https://github.com/ViennaRNA/ViennaRNA/blob/master/misc/rna_turner2004.par
[file_param_rna1999]: https://github.com/ViennaRNA/ViennaRNA/blob/master/misc/rna_turner1999.par
[file_param_dna2004]: https://github.com/ViennaRNA/ViennaRNA/blob/master/misc/dna_mathews2004.par
[file_param_dna1999]: https://github.com/ViennaRNA/ViennaRNA/blob/master/misc/dna_mathews1999.par
[file_param_andronescu2007]: https://github.com/ViennaRNA/ViennaRNA/blob/master/misc/rna_andronescou2007.par
[file_param_langdon2018]: https://github.com/ViennaRNA/ViennaRNA/blob/master/misc/rna_langdon2018.par
[file_param_inosine]: https://github.com/ViennaRNA/ViennaRNA/blob/master/misc/rna_mod_inosine_parameters.json
[file_param_pseudouridine]: https://github.com/ViennaRNA/ViennaRNA/blob/master/misc/rna_mod_pseudouridine_parameters.json
[file_param_m1Ψ]: https://github.com/ViennaRNA/ViennaRNA/blob/master/misc/rna_mod_n1methylpseudouridine_parameters.json
[file_param_m5C]: https://github.com/ViennaRNA/ViennaRNA/blob/master/misc/rna_mod_m5C_parameters.json
[file_param_m6A]: https://github.com/ViennaRNA/ViennaRNA/blob/master/misc/rna_mod_m6A_parameters.json
[file_param_7DA]: https://github.com/ViennaRNA/ViennaRNA/blob/master/misc/rna_mod_7DA_parameters.json
[file_param_purine]: https://github.com/ViennaRNA/ViennaRNA/blob/master/misc/rna_mod_purine_parameters.json
[file_param_dihydrouridine]: https://github.com/ViennaRNA/ViennaRNA/blob/master/misc/rna_mod_dihydrouridine_parameters.json
[vrna_website]: https://www.tbi.univie.ac.at/RNA
[vrna_github]: https://github.com/ViennaRNA/ViennaRNA
[vrna_website_manpages]: https://www.tbi.univie.ac.at/RNA/documentation.html#programs
[vrna_website_packages]: https://www.tbi.univie.ac.at/RNA/#binary_packages
[doxygen_website]: https://www.doxygen.nl
[vrna_refman_website]: https://www.tbi.univie.ac.at/RNA/ViennaRNA/refman
[vrna_refman_epars]: https://www.tbi.univie.ac.at/RNA/ViennaRNA/refman/group__energy__parameters__rw.html
[vrna_refman_mod_base]: https://www.tbi.univie.ac.at/RNA/ViennaRNA/refman/group__modified__bases.html
[vrna_rtfm]: https://viennarna.readthedocs.io
[bioconda_website]: https://bioconda.github.io
[vrna_bioconda_website]: http://bioconda.github.io/recipes/viennarna/README.html
[vrna_pypi_website]: https://pypi.org/project/ViennaRNA
[vrna_refman_config]: https://www.tbi.univie.ac.at/RNA/ViennaRNA/refman/install.html#configuration
[vrna2_paper]: https://almob.biomedcentral.com/articles/10.1186/1748-7188-6-26
[vrna_paper]: https://link.springer.com/article/10.1007/BF00818163
[nndb_paper]: https://dx.doi.org/10.1093/nar/gkp892
[param2004_paper]: https://doi.org/10.1073/pnas.0401799101
