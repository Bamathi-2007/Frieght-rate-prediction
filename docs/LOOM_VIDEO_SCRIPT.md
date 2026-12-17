# Loom Video Script — Spotter AI Freight Rate Prediction Assessment

- **Target Duration:** ~2 minutes 30 seconds (150 seconds)
- **Format:** Camera ON + Screen Share
- **Recommended Pace:** ~145–155 words per minute (natural, clear, unhurried)

---

## 1. Introduction (0:00 – 0:15 | 15 seconds)

**On screen:** GitHub repository landing page (`README.md` visible).

> "Hi, I'm Bamathi. This is my walkthrough of the freight-rate prediction project for the Spotter AI Machine Learning Engineer assessment. In this video, I'll cover the problem setup, data quality and leakage controls, the final LightGBM model, our chronological backtest results, and the packaged deliverables."

---

## 2. Problem and Dataset (0:15 – 0:35 | 20 seconds)

**On screen:** Scroll briefly through `README.md` or open `reports/FINAL_MODEL_REPORT.pdf` (Page 1, Section 1).

> "The goal is to predict `posted_rate`, a positive continuous dollar rate per freight load. The development dataset has 48,000 labeled records from January through October 2025, and the validation set has 12,000 unlabeled records from November through December 2025, alongside a fixed 31-day December scenario."

---

## 3. Data Quality and Preprocessing (0:35 – 1:05 | 30 seconds)

**On screen:** Show `src/data.py` and `src/evaluation.py` (or Page 1, Section 2 of the PDF report).

> "During data inspection, we found 300 missing weights and 292 negative weight entries in training, plus 165 missing weights in validation. Negative weights are sign errors, so we fix them row-by-row using absolute value, and we leave missing weights as-is for LightGBM's native missing-value handling. We also flag loads at or above the 47,500-pound weight cap.
>
> For outlier handling, an inherited training-only rule flags 677 of the 48,000 training rows using a 0.5 log-deviation threshold within 20 distance quantile bins and equipment. Importantly, this filter is fitted strictly on training labels and never applied to validation. To prevent data leakage, all features are strictly row-local—we excluded `market_index` and `quote_signal` because their historical availability at prediction time was not established."

---

## 4. Model and Feature Engineering (1:05 – 1:35 | 30 seconds)

**On screen:** Show `src/model.py` and `src/features.py`.

> "The final model is a three-seed LightGBM regressor ensemble using seeds 42, 43, and 44, with predictions averaged across the three models. Rather than predicting raw dollars directly, the model predicts `log(posted_rate / distance)` and transforms the averaged prediction back to dollars per load.
>
> We use 14 static features across five groups: distance metrics—distance, log distance, haversine, and distance ratio; continuous geographic coordinates and coordinate deltas; equipment category; weight and the weight-cap indicator; and day of the week."

---

## 5. Validation and Findings (1:35 – 2:10 | 35 seconds)

**On screen:** Show `outputs/evaluation_metrics_pooled.csv` and Page 2 of `reports/FINAL_MODEL_REPORT.pdf`.

> "To evaluate temporal generalization, we used chronological validation across three disjoint forward blocks—May–June, July–August, and September–October—with April as a warm-up month. Across all 28,890 outer validation rows, the pooled development backtest metrics for the static LightGBM model are: MAE of 131.989, RMSE of 638.523, MAPE of 5.501%, Median APE of 2.630%, and R-squared of 0.823956.
>
> Two important disclosures: first, model and feature selection were informed by earlier overlapping development work, so these backtest numbers are development evidence rather than an independent holdout estimate. Second, November and December ground-truth labels are unavailable locally, so final hidden-validation accuracy cannot be calculated."

---

## 6. Deliverables and Conclusion (2:10 – 2:30 | 20 seconds)

**On screen:** Switch to GitHub repo tree, briefly show `validation_predictions.csv`, `reports/FINAL_MODEL_REPORT.pdf` (Page 4), and `outputs/candidate_december.png`.

> "All deliverables are published in this GitHub repository: the 12,000-row `validation_predictions.csv`, the five-page `FINAL_MODEL_REPORT.pdf`, and the official 31-day December scenario chart.
>
> Overall, this project reinforced how critical row-level data quality checks, strict leakage prevention, chronological validation, and transparent reporting of evaluation boundaries are in production ML. Thank you for watching."
