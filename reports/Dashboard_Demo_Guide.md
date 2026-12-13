# Dashboard Demonstration Guide

## Launch
```
.venv\Scripts\python.exe src\dashboard_flask.py     # Windows, from the project folder; opens http://127.0.0.1:5000
```
Stop it with Ctrl+C in the terminal. Requirements: the project's Python 3.12 environment plus Flask (matplotlib, pandas, numpy, scikit-learn, joblib are already used by the project). An earlier Tkinter version remains as `src/dashboard.py`. (`python-pptx` is only needed to rebuild the slides with `src/make_presentation.py`.)
Automatic check: `python src/dashboard_flask.py --selftest` renders every section, checks the displayed test numbers, serves every chart, runs valid/invalid predictions and verifies the test-access log is unchanged (last run: 52 PASS, 0 FAIL; log in `presentation/dashboard_flask_selftest.txt`). Screenshots: `presentation/screenshots_web/`.

## Suggested 5-minute demonstration
0. **Teacher requirements** (sidebar item 2) — show the ten requirements and where each is met; say that the instructor asked for a *simple* GUI and this uses one accent colour.
1. **Overview** — read the one-sentence task, the three scenarios (E2 primary, R secondary, E4 supplementary) and the final test numbers. Point at the class-distribution chart (84.4 % / 15.6 %).
2. **Data & EDA** — use the picture buttons: target distribution, purchase rate by month and visitor type, correlation matrix (PageValues 0.5), box-plots. Read the grey note on label exposure.
3. **Features** — final model's top-12 importances; remind that PageValues is not in the final model.
4. **Model comparison** — scenario buttons, start with E2: Average Precision and ROC-AUC bars (error bars = sd over 5 folds), precision/recall/F1, table. Say: "RF and CatBoost are tied; these are validation numbers".
5. **E2 / R / E4** — grouped bars: PageValues is the big effect (AP 0.75 → 0.38); ExitRates/BounceRates cost about 0.02 more.
6. **Final test result** — metrics table with bootstrap intervals and the cross-validation column; PR curve, ROC curve and confusion matrix (TN 1,488, FP 571, FN 125, TP 257). Say: "single evaluation, matches cross-validation".
7. **Predict**
   - Press **Predict** with the defaults (score ≈ 0.34, below 0.45 → not flagged).
   - Press **Example: buyer from training data**, then Predict (score ≈ 0.74 → "PURCHASE LIKELY"; the note says it is a training row, so it is optimistic).
   - Show validation: type `abc` in ExitRates, set ExitRates `1.5`, set ProductRelated `-3` or `2.5`, set ProductRelated `0` with a product time > 0 → each gives a red explanation and no prediction. Set ProductRelated `5000` → prediction with a warning that the value is outside the training range.
   - Explain the output: model **score** (0–1, not a probability), decision at the frozen threshold 0.45, and the test-set context (31 % of flagged sessions bought; 67 % of buyers were flagged).
8. **Limitations** — read the PageValues, completed-session, calibration, tie and label-exposure points.

## Prediction inputs
| Field | Valid input |
|---|---|
| Administrative / Informational / ProductRelated pages | whole numbers ≥ 0 |
| Durations (seconds) | numbers ≥ 0; must be 0 if the page count is 0 |
| BounceRates, ExitRates | numbers from 0 to 1 (warning if BounceRates > ExitRates) |
| Month | one of the 10 months present in the data (no Jan, Apr) |
| Visitor type, closeness to special day, traffic type, operating system, browser, region | choose from the lists (values seen in the training data) |
| Weekend | tick box |
| PageValues | not an input — the final model excludes it |

## What the dashboard reads
`data/stage7/` (comparison tables, `test_results.json`, `test_predictions.csv`), `data/shoppers_clean.csv`, `figures/*.png`, `models/final_random_forest.joblib`, `models/final_model_meta.json`, `models/final_model_feature_importance.csv`. It never opens the test set (the prediction tab only uses the saved model; the only data loaded for the example buttons are training rows).

## If something goes wrong
- *Port 5000 already in use:* close the other program or the old dashboard window.
- *The page does not open:* browse to http://127.0.0.1:5000 manually.
- *Prediction tab says the model cannot load:* rebuild it with `python src/build_final_model.py` (training data only, about 2 minutes).
