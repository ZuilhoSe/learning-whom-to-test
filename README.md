# Learning whom to test

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25343234.svg)](https://doi.org/10.5281/zenodo.25343234)

Code, aggregated data, trained policies and results for the article

> Z. Rodrigues Castro Segundo, I. Ferreira de Almeida, F. Codeço Coelho. *Learning whom to test: reinforcement learning with patient-specific credit assignment for arbovirus surveillance* (manuscript under submission).

The study trains proximal policy optimization (PPO) agents to allocate laboratory tests (RT-PCR for dengue or chikungunya) to suspected cases in simulated outbreaks. The outbreaks are grounded in notifications from Rio de Janeiro and Recife, Brazil. The agents differ only in how they assign credit. The standard step-wise advantage (arm A) is compared with an advantage estimated along each patient's own timeline (per-case credit, arm C), with a per-patient reward (arm D) and with learned reward redistribution (arm R). Fixed testing rules and the exact case-level optimum serve as references. An equipment-maintenance problem tests whether the result generalizes, and a replay of real Recife suspects checks the policies against laboratory results.

This repository is the frozen version used for the article. It contains no individual patient records.

## Contents

| Path | What it is |
|---|---|
| `dengue_envs/` | Gymnasium environment: SEIR outbreak generator, clinical labels, laboratory queue with delayed results, rewards, spatial surfaces |
| `agents/` | PPO with standard and per-case credit (`agents/ppo/credit.py`), the comparator arms, and the fixed rules (clinician-guided sequential baseline, test-once, test-twice, clinical-only, …) |
| `experiments/` | Training queue (`fila.py`), evaluation (`avaliacao_v7.py`), exact case-level optimum (`otimo_por_caso.py`), surveillance-style rule (`regra_secretaria.py`), maintenance problem (`segundo_problema.py`), Recife replay (`retrospectivo_recife.py`), and all configuration files (`configs/`) |
| `paper/` | `make_figures.py` draws the figures of the article from `results/`; `eval_delay_windows.py` runs the laboratory-delay evaluation |
| `data/rio_notifications_500m_counts.csv` | Rio de Janeiro dengue and chikungunya notifications (2015 to 2016) aggregated as counts per 500-m cell |
| `results/kriging/` | Kriged probability surfaces of each virus for Rio de Janeiro (2015 to 2016) and Recife (2015 to 2025), the 20 bootstrap replicates per city and year used in training, and the inhabited-area masks |
| `results/recife/` | Official neighbourhood polygons and street segments of Recife used for geocoding, plus yearly summaries |
| `results/ppo_v6/<run>/policy_final.pth` | Final actor weights of every trained policy used in the article (5 seeds per arm and scenario) |
| `results/v6_avaliacao/`, `results/analise_casos/`, `results/retrospectivo_recife/`, `results/segundo_problema/` | Per-episode results, case logs of simulated outbreaks and the bootstrap tables behind every number in the article |

Folder, file and variable names are partly in Portuguese, as in the development code.

## Data and privacy

- **Rio de Janeiro.** The individual notifications, with residential coordinates, are not distributed. The repository contains only their counts aggregated in 500-m cells and the kriged surfaces derived from them. Training and evaluation use only these surfaces. The scripts that build them from the individual records (`dengue_envs/data/build_kriging_surfaces.py`, `dengue_envs/data/bootstrap_surfaces.py`) are included for transparency, but they cannot be run without the original file.
- **Recife.** The notification microdata are public in the Recife Open Data Portal (dataset "Casos de Dengue, Zika e Chikungunya", <https://dados.recife.pe.gov.br/dataset/casos-de-dengue-zika-e-chikungunya>, licence ODbL). The individual files and their geocoded version are not redistributed here. To rebuild the Recife surfaces or to run the retrospective replay, download the yearly files into `results/recife/raw/` (see `dengue_envs/data/recife.py`) and run `python -m dengue_envs.data.build_recife_surfaces`. The street and neighbourhood layers in `results/recife/geo/` come from the same portal (dataset "Área urbana", ODbL). Derived surfaces are provided with attribution to the portal.

## Installation

Python 3.12. With [Poetry](https://python-poetry.org/):

```bash
poetry install
```

`pyproject.toml` pins PyTorch wheels for CUDA 13. On a machine without that CUDA version, install the PyTorch build that matches your machine first. Training and evaluation also run on the CPU.

## Reproducing the article

All commands run from the repository root.

1. **Evaluate the published policies** on the fixed test outbreaks (seeds 3001 to 3030) and compute the bootstrap tables:
   ```bash
   python -m experiments.avaliacao_v7 --workers 4
   python -m experiments.avaliacao_v7 --analisa
   ```
   The per-episode results already in `results/v6_avaliacao/` are reused. Delete a file there to recompute it.
2. **Retrain from scratch** (optional): `python -m experiments.fila --paralelo 4` runs every training configuration in `experiments/configs/train/v6/`, for example `rio_C_s45.yaml` (Rio de Janeiro, per-case credit, seed 45). Each run takes 300,000 environment steps.
3. **Other analyses:**
   - `python -m experiments.otimo_por_caso` computes the case-level optimum.
   - `python -m experiments.regra_secretaria --workers 4` evaluates the surveillance-style rule.
   - `python -m experiments.segundo_problema` runs the maintenance problem.
   - `python -m experiments.retrospectivo_recife` runs the Recife replay; it needs the public Recife files (see above).
4. **Laboratory delay:** `python paper/eval_delay_windows.py` evaluates the Rio de Janeiro per-case policies and the baseline at delays from 1 to 14 days and writes `paper/img/delay_windows.csv`, which is already included.
5. **Figures:** `python paper/make_figures.py` writes the figures to `paper/img/`.
6. **Tests:** `python -m pytest`.

## Licence

Code: MIT (see `LICENSE`). Aggregated data, surfaces, trained weights and results produced by this study: CC BY 4.0. Recife layers and Recife-derived surfaces: ODbL, from the Recife Open Data Portal.

## Funding

Wellcome Trust (grant 226088/Z/22/Z), through the Mosqlimate project.

## Citation

Cite the version of record archived at Zenodo: https://doi.org/10.5281/zenodo.25343234 (all versions: https://doi.org/10.5281/zenodo.25343233). See also `CITATION.cff`.
