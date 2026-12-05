# Balmer Degeneracies and Paschen Diagnostics in Little Red Dots

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24860025.svg)](https://doi.org/10.5281/zenodo.24860025)

Reproduction package for *Balmer Degeneracies and Paschen Diagnostics in Little Red Dots* (Haoyu Wang, 2026; repository [`NianSi-AI/lrd-paschen-degeneracies`](https://github.com/NianSi-AI/lrd-paschen-degeneracies); Zenodo DOI [`10.5281/zenodo.24860025`](https://doi.org/10.5281/zenodo.24860025)).

This repository provides the 3D radiative-transfer solvers, vector Stokes cavity Monte Carlo codes, competing-rate 1D Milne--Schwarzschild $E_3$ multilevel hydrogen slab solvers, pure-hydrogen ($\mathrm{H\,I} + \mathrm{H}^-$) quantum continuous-opacity tables, native-pixel JWST/NIRSpec forward observation operators, conditional Paschen forecast ensembles, figure scripts, and manuscript source.

## Run

Tested with Python 3.12.4 and TeX Live 2023 (`aastex631.cls`, `aasjournal.bst`). From a fresh checkout:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --pdf
```

- `python reproduce.py --pdf` verifies the SHA-256 checksums of the baseline configuration (`data/frozen_rules_p3.json`), extracted JWST/NIRSpec archives, and transport modules; reconstructs all 1,216 numerical LaTeX macros into `build/numbers.tex`; regenerates all four publication vector figures in `build/figures/`; and compiles `build/main.pdf`.
- `python reproduce.py` executes the full macro verification and figure regeneration offline without requiring a TeX installation.
- `python reproduce.py --full --pdf` additionally recomputes the radiative-transfer, 1D $E_3$ slab, Monte Carlo, population covariance, Balmer wing, and conditional Paschen ensemble tables from scratch before generating `build/numbers.tex`, `build/figures/`, and `build/main.pdf`.

Each run writes exclusively to an empty `build/` directory with bytecode generation disabled (`PYTHONDONTWRITEBYTECODE=1`). Move or delete `build/` before starting another run.

## Repository Structure

| Path | Contents |
|---|---|
| `reproduce.py` | Single-command deterministic verification, figure regeneration, and PDF build entry point. |
| `data/frozen_rules_p3.json` | Sample tier definitions, model parameter bounds, primary test statistics, and SHA-256 input/code manifests. |
| `data/jwst/` | Extracted JWST/NIRSpec spectra, per-source LSF and continuum-sideband operators, and broad-$\mathrm{H}\alpha$ catalog (`N = 40` population sample, `N = 20` high-S/N window sample, and `N = 3` / `33` same-grating Balmer archives) from Paper I ([`arXiv:2611.24217`](https://arxiv.org/abs/2611.24217)) and Paper II ([`arXiv:2611.29615`](https://arxiv.org/abs/2611.29615); Zenodo DOI [`10.5281/zenodo.24426322`](https://doi.org/10.5281/zenodo.24426322)). |
| `data/transport/`, `data/results/` | Spherical resolvent, vector Stokes cavity, multilevel operator ablation, competing-rate 1D $E_3$ slab, JWST population covariance, native-pixel Balmer wing, and conditional Paschen forecast outputs. |
| `src/` | Radiative-transfer, microphysical, statistical, macro-export, and Matplotlib figure modules. |
| `manuscript/` | Preprint LaTeX source (`main.tex`) and bibliography (`references.bib`). |

## License

Software and analysis scripts are released under the MIT License; derived tables, figures, and manuscript files are released under Creative Commons Attribution 4.0 International (CC BY 4.0). See `LICENSE`.
