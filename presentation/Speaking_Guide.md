# Speaking Guide — Final Presentation (about 15 minutes + questions)

File: `presentation/Final_Presentation.pptx` (17 slides, speaker notes included in each slide).
Rule for every number: say whether it is **cross-validation (training portion)** or **final test**. Only slides 12–13 show test results.

| Slide | Time | What to say (key sentences) |
|---|---|---|
| 1 Title | 0:30 | "I predict whether an online shopping session ends in a purchase. My final model is a Random Forest and it reaches a test Average Precision of 0.373 and ROC-AUC of 0.786." |
| 2 Problem | 1:00 | Question, why it matters, **imbalance** (15.6 % buyers) → accuracy is misleading → Average Precision, ROC-AUC, F1, precision, recall. State early: the model works on **completed-session summaries**, not live sessions. |
| 3 Dataset | 1:00 | UCI Online Shoppers Purchasing Intention (Sakar et al., 2019), 12,330 sessions × 18 attributes, one year. Split 9,764 training / 2,441 test, stratified, seed 42. |
| 4 Cleaning & EDA | 1:00 | 125 exact duplicates removed (12,205 left). No missing values. Outliers kept (plausible). PageValues is the strongest correlate (0.5). **Disclose**: the EDA looked at the labels of all rows, including rows later used as test; no rule or feature was derived from it. |
| 5 Features | 1:00 | Engineered ratios/logs/indicators; selection (correlation filter → mutual information + Random Forest importance → top 20) happens **inside every training fold**, so validation labels never influence it. Final model: 21 features + 6 categorical columns. |
| 6 Models | 1:00 | One sentence per model; class weights for all; different search budgets (LR 11/11, DT 12/12, RF 12/18, CatBoost 12/27) — say this openly. |
| 7 Random Forest maths | 1:30 | Bootstrap + random feature subset √p at each split; Gini impurity and split gain; average of 500 trees; variance formula ρσ² + (1−ρ)σ²/B; class weights 3.2 vs 0.59 → the score is **not** a probability; predict "purchase" if score ≥ 0.45. |
| 8 Methodology | 1:00 | Nested CV: 5 outer folds assess, 3 inner folds tune; Average Precision for tuning; threshold from inner out-of-fold predictions; everything inside the pipeline; test set closed. |
| 9 PageValues | 1:30 | Google Analytics page-level value built from purchases. Not a copy of the label (959 non-buyers have PageValues > 0, 298 buyers have 0), but availability at prediction time and the aggregation window cannot be verified → **E2 (without) is primary**, R (with) secondary, E4 (also without ExitRates/BounceRates) supplementary. |
| 10 CV comparison | 1:30 | Two tiers: RF and CatBoost (AP ≈ 0.38) vs LR and DT (≈ 0.32). RF vs CatBoost: difference 0.006 — a tie. |
| 11 Scenarios | 0:45 | PageValues carries most of the signal (AP 0.75 → 0.38). Removing ExitRates/BounceRates too costs only about 0.02 more. The ordering of the models never changes. |
| 12 Selection | 1:00 | Rule written before the decision. RF chosen for cost (≈ 6× cheaper tuning), simplicity, stable settings — **not** for a meaningful accuracy gain. |
| 13 Test results | 1:00 | AP 0.373, ROC-AUC 0.786, F1 0.425, precision 0.310, recall 0.673. Matches cross-validation (0.380 / 0.779 / 0.428) → no sign of overfitting. Test opened **once**. |
| 14 Confusion matrix | 1:00 | TN 1,488, FP 571, FN 125, TP 257. 257 of 382 buyers found; 257 of 828 flagged bought → about 2.2 false alarms per buyer. The threshold trades recall against precision. |
| 15 Dashboard | 2:00 | Live demo (see `reports/Dashboard_Demo_Guide.md`). |
| 16 Limitations | 1:00 | Read the list honestly; do not defend what the data cannot show. |
| 17 Conclusion | 0:30 | Four sentences; invite questions. |

## Things never to say
- "The model predicts purchase probability" → say "model score".
- "The model works in real time" → it has not been validated for live sessions.
- "Random Forest is better than CatBoost" → they are practically tied.
- "The with-PageValues result (AP 0.75) is our performance" → it is the secondary scenario.
- "The test set was never looked at" → say "the test set was never used for modelling decisions; Stage 3 EDA computed label statistics on all rows".
