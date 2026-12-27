# alian
Specific heppyy use for ALICE analysis

# quick start

```
git clone git@github.com:matplo/yasp.git
cd yasp
./yaspenv.sh
yasp -mi bundle/hepbase

# assuming all good
module load bundle/hepbase

git clone git@github.com:matplo/heppyy.git
cd heppyy
./install_with_yasp.sh

module load heppyy

git clone git@github.com:matplo/alian.git
cd alian
./install_with_yasp.sh

module load alian
```

# installing on Perlmutter (NERSC)

The quick start needs these extra steps on Perlmutter:

- **Use a Python 3.11 with development headers.** The system `python3.11` has
  no `Python.h`, so LHAPDF, ROOT and heppyy fail to build against it. Load
  cray-python before the first `./yaspenv.sh`, which is when the venv gets
  created (a `python/3.11` module does not exist here):
  ```
  module load cray-python/3.11.7
  ./yaspenv.sh
  ```
  A venv stays tied to the Python it was created with. To switch Python
  later, delete `yasp/venvyasp` and run `./yaspenv.sh` again.
- **Install the Python packages into the venv** (inside the yasp shell). For
  the build, `python -m pip install cython numpy swig`: LHAPDF needs Cython,
  heppyy needs NumPy and SWIG. For the analysis code,
  `python -m pip install uproot awkward pandas pyarrow matplotlib duckdb jinja2 ipython`.
- **Build on a compute node**, not a login node. Compiling ROOT with all cores
  on a login node gets killed:
  ```
  salloc -N 1 -C cpu -q interactive -t 03:00:00
  yasp -mi bundle/hepbase --yasp-define n_cores=64
  ```
- **fastjet 3.5.1** fails in `autoreconf` with
  `required file './README' not found`. Fix: in `yasp/recipes/fastjet/default.sh`,
  before the first `autoreconf`, symlink `README -> README.md` in the fastjet
  source and in `plugins/SISCone/siscone`.
- **Build heppyy and alian with the Cray compiler wrapper**, the same compiler
  ROOT was built with. Otherwise CMake picks `/usr/bin/c++` (GCC 7.5):
  ```
  CXX=CC ./install_with_yasp.sh
  ```
- **`module load bundle/hepbase` prints "Unloading the cpe module is
  insufficient..."**: harmless. Do not run the restore script it suggests. To
  silence it, delete the Cray system-module lines (`craype-*` through
  `darshan/default`) from `yasp/software/modules/bundle/hepbase`.

Environment in a new shell:
```
source <yasp>/venvyasp/bin/activate
source <yasp>/.venvstartup.sh
module load bundle/hepbase heppyy alian
```

# recompile
```
./install_with_yasp.sh
module load alian
```

