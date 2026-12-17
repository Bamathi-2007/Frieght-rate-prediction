# Final repository audit

**Verdict: READY FOR GITHUB UPLOAD WITH DOCUMENTED LIMITATIONS.** The code and artifact package is coherent and the prediction/scorer checks pass. Full assessment completion still requires a separately recorded Loom video, GitHub publication by the user, and a visual review of the PDF. A clean dependency install was blocked by the local package index, so it is not claimed as verified.

## Checklist

| Area | Result | Evidence / limitation |
|---|---|---|
| Prediction pipeline | PASS | Fixed three-seed LightGBM, row-local features, training-only outlier fit, template order validation, and positive finite output checks. No model or prediction was changed during packaging. |
| Temporal evaluation | PASS WITH LIMITATION | Three disjoint chronological blocks; April is training warm-up. Fold-derived preprocessing and chronological OOF residuals are tested. Backtest dates had prior V1 model/feature-selection exposure, so scores are development evidence. |
| Tests | PASS | 17 tests passed in 7.78s using the existing assessment runtime. Tests use synthetic data and do not require the private assessment CSVs. |
| Official scorer | PASS | Unmodified `score.py` validated 12,000 predictions and 31 fixed December dates and generated `outputs/candidate_december.png`. It does not calculate hidden-label accuracy. |
| Prediction file | PASS | 12,000 rows, exact ordered columns `load_id,predicted_rate`, exact supplied template ID order, all rates finite and positive. |
| December scenario | PASS | All 31 dates from Dec 1–31 and six supplied scenario fields match `december_chart_inputs.csv` row by row. |
| Dependencies | PASS WITH LIMITATION | `requirements.txt` declares imports used by production and tests. A fresh `.venv_verify` was created, but package installation could not complete because the configured package index returned no distributions for NumPy. No clean-install success is claimed. |
| PDF report | PASS WITH LIMITATION | Five-page PDF regenerated from the included HTML and official scorer chart. PDF structure, embedded image object, chart draw call, and page count checked. No PDF viewer/renderer is installed and the browser surface is unavailable, so visual clipping/readability review remains unverified. |
| Assessment deliverables | PASS WITH LIMITATION | The provided instructions require an accessible GitHub repository, `validation_predictions.csv`, a report with the validation approach, the official December chart, and a separate 2–3 minute camera-on Loom walkthrough. Repository files, prediction, report, and chart are packaged; the video must be recorded separately and GitHub publication remains for the user. |
| Data and secrets | PASS | No training/validation CSVs, virtual environments, caches, experiment history, credentials, or personal absolute paths are included. Data directory contains only an input-filename README. |
| GitHub packaging | PASS WITH LIMITATION | The ZIP has one `freight-rate-prediction-v2/` top-level folder and no Git metadata. It is prepared for upload; no remote repository was created and nothing was published. |

The official assessment PDF was present at the supplied local path. Its parsed instructions match the repository deliverables listed above. It also requests the separate Loom walkthrough; that item cannot be represented by this archive.

## Reproduction commands

Run from the repository root after placing the assessment CSVs in `data/`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.submission
.\.venv\Scripts\python.exe score.py --predictions validation_predictions.csv --december-predictions outputs/december_predictions.csv --output-dir outputs
.\.venv\Scripts\python.exe -m src.evaluation
.\.venv\Scripts\python.exe -m pytest -q
```

The submission command requires `train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, and `december_chart_inputs.csv`. The evaluation command requires `train_test.csv`. The test suite only uses synthetic data. On the packaging machine, the dependency install command was attempted in a newly created environment and blocked by the unavailable package index; installation and the commands above remain reproducible where the declared packages can be installed.

## Package contents

```text
freight-rate-prediction-v2/
├── data/README.md
├── docs/FINAL_AUDIT.md
├── outputs/
│   ├── candidate_december.png
│   ├── december_predictions.csv
│   ├── evaluation_metrics_by_block.csv
│   ├── evaluation_metrics_pooled.csv
│   └── official_scorer_output.txt
├── reports/
│   ├── FINAL_MODEL_REPORT.pdf
│   ├── build_pdf.py
│   └── final_model_report.html
├── src/
├── tests/
├── .gitignore
├── README.md
├── requirements.txt
├── score.py
└── validation_predictions.csv
```

The serialized model is not shipped. The model file from the development workspace records its original module path; including it in this reorganized package would not provide a reliable import path. Running `src.submission` with the assessment data creates a package-compatible model at `outputs/final_model.joblib`.
