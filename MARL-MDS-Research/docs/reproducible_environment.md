# Reproducible environment and packaging

The `requirements*.txt` files use minimum-version constraints, not a fully
resolved lock. Do not treat them as a tested environment lock or add exact
pins without a measured target-platform resolution. Record a platform-specific
`python -m pip freeze` output with each training/evaluation run and retain the
Python version, OS, PyTorch build, CUDA runtime, accelerator model/VRAM, and
checkpoint revisions in that run's manifest.

Install from `MARL-MDS-Research/` in this order:

```powershell
# 1. Base analysis, data preparation, and tests
python -m pip install -r requirements.txt

# 2. Choose/install the PyTorch wheel separately for the selected OS/CUDA mode.
#    Then install optional model inference and training packages.
python -m pip install -r requirements-optional.txt

# 3. Add evaluation-only dependencies when running those metrics.
python -m pip install -r requirements-evaluation.txt

# 4. Add publication dependencies when building DOCX/figures.
python -m pip install -r requirements-publication.txt
```

Do not install every optional stack by default. Select the PyTorch wheel that
matches the actual OS/CUDA environment using PyTorch's official installation
instructions before installing `requirements-optional.txt`; that file
intentionally does not pin a CUDA-specific wheel. Record the resolved environment
with each run; these requirement files are not lockfiles and no exact version
pins are claimed as tested.

The parent `ml/` Git repository contains `package.json` and `package-lock.json`
for Node tooling outside this Python/LaTeX project. They are not project
dependencies and must not be used by the MARL-MDS environment or publication
build. There is no `package.json` or `package-lock.json` in
`MARL-MDS-Research/` itself.
