# Final Project Report — Predicting Online Shoppers' Purchase Intention

Detailed decision log: `PROJECT_DECISIONS_AND_EXECUTION_REPORT.md`. Kurdish reports for Stages 1–4: `reports/step1…step4_*_ku.md`.
Reading rule: **cross-validation (CV)** = 5-fold nested CV on the 9,764 training sessions (used for model choice); **test** = the single final evaluation on 2,441 held-out sessions.

## Requirement 1 — Problem definition
Predict whether an online-shopping session ends in a purchase (`Revenue = 1`) from a summary of the session. It matters for understanding which browsing behaviour goes with buying and for planning in online shops. Only 15.6 % of sessions are purchases, so Average Precision (primary), ROC-AUC, F1, precision and recall are used instead of accuracy. Scope actually delivered: **classification of completed sessions**; live prediction during a session is not validated.

## Requirement 2 — Dataset
UCI *Online Shoppers Purchasing Intention Dataset* (Sakar & Kastro, 2018; Sakar et al., 2019; CC BY 4.0): 12,330 sessions × 18 attributes (10 numeric, 8 categorical/binary), covering one year; file `online_shoppers_intention.csv`. BounceRates, ExitRates and PageValues are Google Analytics page-level metrics.

## Requirement 3 — Data cleaning and EDA
125 exact duplicates removed → 12,205 sessions (15.63 % buyers); no missing values; 'June' normalised to 'Jun'; extreme durations kept; only 10 months occur. Findings: PageValues has the strongest correlation with Revenue (0.5), ExitRates is negative, BounceRates/ExitRates and product pages/duration are strongly correlated. Figures: `figures/01…05_*.png`, shown in the dashboard. *Limitation:* the EDA computed label-conditional statistics on all rows, including rows later placed in the test set; no cleaning rule or feature definition was derived from them, but the test set is not completely label-blind.

## Requirement 4 — Feature engineering and selection
Engineered features: totals, average time per page, product-page share and time share, log durations, `BounceExitGap`, `HasPageValue`, visitor and month/season indicators, traffic groups. Selection is performed **inside every training fold** (correlation filter |r| > 0.95 → mutual information + Random Forest importance → top 20 plus strong RF features). The final model uses 21 selected features plus 6 categorical columns, with the PageValues family removed (scenario E2). Selection is stable across folds (mean Jaccard ≈ 0.85–0.87).

## Requirement 5 — Proposed model
Final model: **Random Forest** (500 trees, unlimited depth, `min_samples_leaf = 5`, class-balanced, threshold 0.45). Mathematics and rationale: `reports/Random_Forest_Explained.md`. Compared candidates: Logistic Regression, Decision Tree, CatBoost.

## Requirement 6 — Training and testing
Stratified 80/20 split (seed 42). Nested CV on the training portion (5 outer × 3 inner folds), tuning on Average Precision, threshold from inner out-of-fold predictions, all preprocessing inside pipelines, identical folds for all models/scenarios. Final model refit on the full training portion and evaluated once on the test set.

| Final test result (Random Forest, E2, threshold 0.45) | Value | 95 % bootstrap interval | CV (E2) |
|---|---|---|---|
| Average Precision | 0.373 | 0.329–0.423 | 0.380 ± 0.027 |
| ROC-AUC | 0.786 | 0.764–0.807 | 0.779 ± 0.014 |
| F1 | 0.425 | 0.389–0.458 | 0.428 ± 0.017 |
| Precision | 0.310 | 0.280–0.340 | 0.325 ± 0.019 |
| Recall | 0.673 | 0.623–0.721 | 0.631 ± 0.055 |

Confusion matrix: TN 1,488, FP 571, FN 125, TP 257 (about 2.2 false alarms per true buyer). Files: `data/stage7/test_results.json`, `test_predictions.csv`, `test_curves_and_confusion.png`.

## Requirement 7 — Comparison with existing models (CV, scenario E2, mean ± sd over 5 folds)
| Model | Avg Precision | ROC-AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|
| Logistic Regression (extended C grid) | 0.324 ± 0.028 | 0.745 ± 0.023 | 0.388 ± 0.020 | 0.287 ± 0.014 | 0.602 ± 0.056 |
| Decision Tree | 0.315 ± 0.016 | 0.732 ± 0.013 | 0.380 ± 0.009 | 0.284 ± 0.022 | 0.583 ± 0.054 |
| **Random Forest** | **0.380 ± 0.027** | 0.779 ± 0.014 | 0.428 ± 0.017 | 0.325 ± 0.019 | 0.631 ± 0.055 |
| CatBoost | 0.374 ± 0.028 | 0.781 ± 0.015 | 0.429 ± 0.013 | 0.338 ± 0.015 | 0.591 ± 0.026 |

Differences: Random Forest and CatBoost beat Logistic Regression and Decision Tree by 0.05–0.065 AP in all 5 folds (improvement of about 17 % relative AP over the best of those). Random Forest vs CatBoost: ΔAP 0.006 ± 0.014 — practically tied; Random Forest was selected on a pre-written tie-break rule (≈ 6× cheaper tuning, only scikit-learn, stable hyper-parameter family, higher recall), not because of a meaningful accuracy advantage. Search budgets differed (LR 11/11, DT 12/12, RF 12/18, CatBoost 12/27).

Scenario comparison (CV AP): E2 without PageValues (primary) 0.38; R with PageValues (secondary) 0.75; E4 also without ExitRates/BounceRates (supplementary) 0.36 (RF). Model ordering is the same in all scenarios.

## Requirement 8 — Python GUI dashboard
`src/dashboard_flask.py` (Flask web app; templates and styles in `src/web/`). Ten sections: Overview, **Teacher requirements** (maps each of the ten requirements to the work), Data & EDA, Features, The model (Random Forest mathematics), Model comparison, E2/R/E4, Final test result, Predict (input validation, frozen model, threshold 0.45), Limitations. Single blue accent on a light background. Launch: `python src/dashboard_flask.py`. Guide: `reports/Dashboard_Demo_Guide.md`. Self-test: 52 checks passed. (The earlier Tkinter version is kept as `src/dashboard.py`.)

## Requirement 9 — Results and visualisation
The dashboard shows: class distribution, EDA figures, feature importance, Average Precision / ROC-AUC / precision / recall / F1 comparisons, E2-R-E4 comparison, final test metrics with intervals, confusion matrix, ROC and Precision–Recall curves (drawn from the saved test predictions, no re-scoring), each with title, labelled axes and a one-line explanation, with CV and test results clearly separated.

## Requirement 10 — Final presentation
`presentation/Final_Presentation.pptx` (17 slides with speaker notes), `presentation/Speaking_Guide.md`, `presentation/Instructor_QA.md` (28 questions), `reports/Random_Forest_Explained.md`, `reports/Dashboard_Demo_Guide.md`, dashboard screenshots in `presentation/screenshots/`.

## Limitations (all stated in the dashboard and slides)
1. PageValues availability at prediction time (and whether the session's own purchase is inside it) is unresolved → E2 is primary; ExitRates/BounceRates availability is also uncertain and the final model uses them (E4 shows removing them costs ≈ 0.02 AP).
2. Completed-session data: real-time prediction is not validated.
3. Scores are not calibrated probabilities.
4. Random Forest ≈ CatBoost; unequal tuning budgets.
5. Stage 3 EDA looked at labels of all rows including later test rows.
6. One shop, about 10 months, no time-based split; CV numbers used for model choice are mildly optimistic (the test result is the final estimate).
7. Absolute performance without PageValues is modest (test AP 0.373 vs base rate 0.156).
