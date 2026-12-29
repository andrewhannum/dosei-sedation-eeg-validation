# DOSE-I sedation EEG validation

This repository holds the analysis and plotting code for the paper "Frontal EEG Tracks Propofol Sedation Depth Beyond a Pharmacokinetic Model but Adds Little to Forecasting Loss of Responsiveness".

The scripts test frontal EEG predictor families against Schnider and Eleveld pharmacokinetic models on the open DOSE-I dataset.

## Data

Download version 2 of the DOSE-I dataset from Zenodo (record 22145442, concept DOI `10.5281/zenodo.18483291`). DOSE-I is released under Creative Commons Attribution 4.0 with a no-re-identification data use agreement.

Unpack the archives under `data/dose-i/` with this directory layout:

```text
data/dose-i/
  data/data/10-*.csv
  artifacts/artifacts/artifacts/10-*_artifacts.csv
  pEEG/pEEG/pEEG/10-*_pEEG.csv
  static/static/DOSE-I_static_data.csv
```

If you store the files in another folder, set `DOSEI_DATA_DIR`. You can also set `DOSEI_WORK_DIR` for cached outputs and `DOSEI_FIG_DIR` for output figures.

## Setup

Install Python 3.12 and the dependencies in `pyproject.toml`. With `uv`, run:

```bash
uv sync
```

## Reproduction steps

Run the scripts from the repository root with `PYTHONPATH=src`.

1. Extract the 33 spectral and complexity features and event tables per recording:

```bash
PYTHONPATH=src uv run python src/extract_features.py 4
```

2. Cache the 100 Hz band-passed raw EEG, artifact masks, and 1 Hz processed-EEG parameters:

```bash
PYTHONPATH=src uv run python src/cache_signals.py 3
```

3. Train the cross-fitted 1-D convolutional neural network on raw EEG (uses a GPU if available):

```bash
PYTHONPATH=src uv run python src/train_cnn.py 8 0 60 cnn_scores
```

To repeat the seed and 120 s window checks, run:

```bash
PYTHONPATH=src uv run python src/train_cnn.py 8 1 60 cnn_s1
PYTHONPATH=src uv run python src/train_cnn.py 8 2 60 cnn_s2
PYTHONPATH=src uv run python src/train_cnn.py 8 0 120 cnn_w120
```

4. Run the main leave-one-recording-out benchmarks for Schnider and Eleveld:

```bash
PYTHONPATH=src uv run python src/run_benchmark.py run --pk schnider --targets loc,roc,moaas
PYTHONPATH=src uv run python src/run_benchmark.py run --pk eleveld --targets loc,roc,moaas
```

5. Run the gradient boosting, horizon, and CNN sensitivity runs:

```bash
PYTHONPATH=src uv run python src/run_benchmark.py run --pk schnider --targets loc --learners gbm
PYTHONPATH=src uv run python src/run_benchmark.py run --pk schnider --targets loc,roc --horizon 30
PYTHONPATH=src uv run python src/run_benchmark.py run --pk schnider --targets loc,roc --horizon 120
PYTHONPATH=src uv run python src/run_benchmark.py run --pk schnider --targets loc,roc,moaas --families cnn --cnn-dir cnn_s1
PYTHONPATH=src uv run python src/run_benchmark.py run --pk schnider --targets loc,roc,moaas --families cnn --cnn-dir cnn_s2
PYTHONPATH=src uv run python src/run_benchmark.py run --pk schnider --targets loc,roc,moaas --families cnn --cnn-dir cnn_w120
```

6. Run the calibration, alarm operating point, MOAA/S within-patient, and pre-sedation sensitivity analyses:

```bash
PYTHONPATH=src uv run python src/run_benchmark.py clinical --pk schnider
PYTHONPATH=src uv run python src/run_benchmark.py clinical --pk eleveld
PYTHONPATH=src uv run python src/run_benchmark.py moaas --pk schnider
PYTHONPATH=src uv run python src/run_benchmark.py moaas --pk eleveld
PYTHONPATH=src uv run python src/run_sensitivity.py
```

7. Run the secondary checks for next-SOC persistence, event-aligned early-warning signals, dose titration, and nested 10-fold validation:

```bash
PYTHONPATH=src uv run python src/run_checks.py nextsoc
PYTHONPATH=src uv run python src/run_checks.py aligned
PYTHONPATH=src uv run python src/run_checks.py titration
PYTHONPATH=src uv run python src/run_checks.py nested-cnn
PYTHONPATH=src uv run python src/run_checks.py nested-eval
```

8. Generate the publication figures from the saved CSV tables:

```bash
PYTHONPATH=src uv run python src/make_figures.py
```

## Repository contents

- `src/paths.py`: Directory configuration from environment variables.
- `src/extract_features.py`: Feature extraction for the 33 EEG features and event tables.
- `src/cache_signals.py`: Raw EEG band-pass filtering, artifact masking, and pEEG caching.
- `src/train_cnn.py`: Grouped 10-fold multi-task 1-D CNN on raw two-channel EEG.
- `src/run_benchmark.py`: Schnider and Eleveld PK simulation, main LORO benchmark, calibration, and MOAA/S decomposition.
- `src/run_checks.py`: Next-SOC persistence, event-aligned early-warning signals, titration controls, and nested stacking checks.
- `src/run_sensitivity.py`: Pre-sedation EEG and demographic prediction of effect-site concentration at first LOC.
- `src/make_figures.py`: Plotting script for the benchmark, MOAA/S, sensitivity, and titration figures.

## License

MIT. See `LICENSE`.
