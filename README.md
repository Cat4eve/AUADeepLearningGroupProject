# Repository Structure & Setup & Reproduction

## Repository Structure
- `src/` — Core implementation (`gates.py`, `layers.py`, `models.py`, `prune_utils.py`, `trainer.py`, `experiments.py`).
- `scripts/run_all.py` — Run `mlp`, `lenet`, `latency`, or `all` experiments.
- `scripts/make_figures.py` — Generate figures in `results/figures/` and print summary tables.
- `report.pdf` — 3-page NeurIPS double-column mini-paper (+ page 4 for References).

## Setup & Reproduction
```bash
pip install -r requirements.txt
python3 scripts/run_all.py --suite all --mlp-epochs 100 --lenet-epochs 80 --batch-size 256
python3 scripts/make_figures.py
```
