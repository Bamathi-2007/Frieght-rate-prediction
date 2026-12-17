# Freight Rate Prediction

LightGBM regression for the Spotter AI freight-rate assessment. The project predicts the positive continuous target `posted_rate` for November–December 2025 loads and generates the supplied fixed December scenario chart.

## Model

- Three LightGBM regressors with seeds 42, 43, and 44; predictions are averaged.
- Target: `log(posted_rate / distance)`, transformed back to dollars per load.
- Static shipment, equipment, geography, and weekday features. `market_index` and `quote_signal` are excluded because their historical prediction-time availability was not established.
- The inherited 0.5 log-deviation rule is fitted on training labels only and excludes 677 of 48,000 Jan–Oct rows in the supplied training set. Its original selection provenance is uncertain.
- No November–December labels are available locally, so final validation accuracy is unknown.

The original V1 project and the development chronology are intentionally not included in this public package. The backtest is still V1-derived development evidence: earlier model and feature decisions had exposure to dates used in the temporal evaluation. Do not treat those figures as an independent holdout estimate.

## Install

Copy the four assessment CSVs into `data/` using these exact names:

```text
train_test.csv
validation.csv
validation_predictions_template.csv
december_chart_inputs.csv
```

The assessment data is not included in this repository.

Create an environment and install dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Reproduce predictions and chart

From the repository root, with all four supplied CSVs in `data/`:

```powershell
.\.venv\Scripts\python.exe -m src.submission
.\.venv\Scripts\python.exe score.py --predictions validation_predictions.csv --december-predictions outputs/december_predictions.csv --output-dir outputs
.\.venv\Scripts\python.exe -m pytest -q
```

The Unix equivalents use `.venv/bin/python`. The submission script fits the fixed model on `data/train_test.csv`, checks validation IDs against `data/validation_predictions_template.csv`, writes `validation_predictions.csv`, serializes a reproducible model under `outputs/`, and predicts the 31 supplied December scenario rows. The official scorer validates prediction formats and creates `outputs/candidate_december.png`; it does not calculate hidden-label accuracy.

To reproduce the chronological evaluation, run:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation
```

It uses Jan–Apr→May–Jun, Jan–Jun→Jul–Aug, and Jan–Aug→Sep–Oct folds. April is training warm-up and is not scored. Training-derived preprocessing is fitted within each fold; each May–October observation is scored once. The packaged evaluation summaries are located at `outputs/evaluation_metrics_by_block.csv` and `outputs/evaluation_metrics_pooled.csv`; rerunning `python -m src.evaluation` (or `.\.venv\Scripts\python.exe -m src.evaluation`) writes regenerated results (`oof_predictions.csv`, `metrics_by_block.csv`, `metrics_pooled.csv`) under `outputs/evaluation/`. This evaluation is for development and reflects prior model-selection exposure.

The automated unit tests use synthetic data and do not require assessment files. Model fitting, official scoring, and the data-backed temporal evaluation require the supplied CSVs. Dependencies are declared in `requirements.txt`.

## Repository map

```text
src/                    preprocessing, static features, model settings, evaluation, submission, chart
tests/                  synthetic unit tests for evaluation, features, and prediction checks
reports/                final PDF report and its editable HTML source/export script
docs/                   final repository audit
outputs/                supplied prediction artifact, December scenario/chart, evaluation summaries (evaluation_metrics_by_block.csv, evaluation_metrics_pooled.csv)
data/README.md          required input filenames; data files are excluded
score.py                supplied official format checker and December chart generator
validation_predictions.csv
```

See `reports/FINAL_MODEL_REPORT.pdf` for the methodology, backtest metrics, and limitations. `docs/FINAL_AUDIT.md` records package verification and exact commands.

The assessment instructions also request a separate 2–3 minute Loom walkthrough with camera on. That video is not part of this code and artifact archive and must be recorded separately.
