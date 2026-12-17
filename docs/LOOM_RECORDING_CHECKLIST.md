# Loom Recording Checklist — Spotter AI Assessment

Use this checklist right before and during your 2–3 minute Loom recording.

## Environment & Recording Setup
- [ ] **Camera ON** throughout the entire recording (face clearly visible, good lighting).
- [ ] **Screen sharing enabled** (full screen or dedicated browser/editor window with clean desktop).
- [ ] **Clear microphone audio** (do a quick 5-second test recording to verify volume and no background noise).
- [ ] **Close unrelated tabs/notifications** (disable OS/browser notifications during recording).
- [ ] **Timer ready** so total duration stays between **2:00 and 3:00** (target **~2:30**).

## Browser & File Tabs Prepared
- [ ] **GitHub repository** open in browser: `https://github.com/Bamathi-2007/Frieght-rate-prediction`
- [ ] **`README.md`** visible on the repository landing page.
- [ ] **Source code & model configuration** open and ready to show:
  - `src/model.py` (fixed LightGBM settings, 3 seeds)
  - `src/features.py` (14 static features)
  - `src/data.py` (row-level cleaning, weight cap)
- [ ] **Final PDF report** open (`reports/FINAL_MODEL_REPORT.pdf`, ready to jump to Pages 1, 2, and 4).
- [ ] **Evaluation metrics** ready (`outputs/evaluation_metrics_pooled.csv` and `outputs/evaluation_metrics_by_block.csv`).
- [ ] **Prediction CSV** ready (`validation_predictions.csv` — showing 12,000 rows and `load_id,predicted_rate` columns).
- [ ] **December chart** ready (`outputs/candidate_december.png` or Page 4 of the PDF).

## Technical & Compliance Guardrails
- [ ] State exact pooled development backtest metrics (`MAE: 131.989`, `RMSE: 638.523`, `MAPE: 5.501%`, `Median APE: 2.630%`, `R²: 0.823956`).
- [ ] Disclose that model/feature choices were informed by earlier overlapping development work (not an independent holdout estimate).
- [ ] Explicitly state that November–December ground-truth labels are unavailable locally, so hidden-validation accuracy is unknown.
- [ ] **No unsupported claims** about final accuracy or hidden validation results.
- [ ] **Total video duration** verified between 2 and 3 minutes before submitting.
