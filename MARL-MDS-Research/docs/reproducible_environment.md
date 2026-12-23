# Reproducible environment and packaging

The `requirements*.txt` files use minimum-version constraints, not a fully
resolved lock. Do not treat them as a tested environment lock or add exact
pins without a measured target-platform resolution. Record a platform-specific
`python -m pip freeze` output with each training/evaluation run and retain the
Python version, OS, PyTorch build, CUDA runtime, accelerator model/VRAM, and
checkpoint revisions in that run's manifest.

Install the base Python dependencies from `MARL-MDS-Research/`:

```powershell
python -m pip install -r requirements.txt
```

Install optional evaluation/model packages only for a planned run. Select the
PyTorch wheel that matches the actual OS/CUDA environment using PyTorch's
official install instructions; `requirements-optional.txt` intentionally does
not pin a CUDA-specific wheel.

The parent `ml/` Git repository contains `package.json` and `package-lock.json`
for Node tooling outside this Python/LaTeX project. They are not project
dependencies and must not be used by the MARL-MDS environment or publication
build. There is no `package.json` or `package-lock.json` in
`MARL-MDS-Research/` itself.
