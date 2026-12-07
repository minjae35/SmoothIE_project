# SmoothIE

Learning smooth visual representations from videos.

## Repository

- `src/smoothie/` – shared code
- `scripts/data/` – dataset preparation
- `scripts/experiments/` – training and evaluation, one folder per experiment
- `scripts/analysis/` – analysis code
- `configs/` – experiment and dataset configs

## Getting started

Python 3.12 with CUDA 12.8:

```bash
pip install -r requirements.txt
```

Set the dataset paths in `configs/datasets.yaml`, then train with

```bash
python scripts/experiments/smoothie_train/train_smoothie.py --stage train
```

Training settings are in `configs/smoothie_train.yaml`. Tests can be run with `pytest tests`.
