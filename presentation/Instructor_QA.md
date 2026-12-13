# Likely Instructor Questions and Accurate Answers

All numbers are from the saved project results (cross-validation = 5-fold nested CV on the 9,764 training sessions; test = the single evaluation on 2,441 held-out sessions).

## Problem and data
**1. Why is accuracy not used?** Only 15.6 % of sessions are purchases; predicting "no purchase" always gives 84 % accuracy but finds no buyer. We use Average Precision (primary), ROC-AUC, F1, precision and recall.

**2. Where does the data come from?** UCI "Online Shoppers Purchasing Intention Dataset" (Sakar & Kastro 2018; Sakar et al., Neural Computing & Applications, 2019), CC BY 4.0: 12,330 sessions, 18 attributes, one year. 125 exact duplicates were removed → 12,205 sessions.

**3. How did you split the data?** Stratified 80/20 with seed 42: 9,764 training, 2,441 test. The test set was not used for tuning, feature selection, threshold choice or model selection, and it was evaluated once.

**4. How did you handle missing values and outliers?** There are no missing values. Extreme durations are plausible (very long sessions), so they were kept; tree models are robust to them and Logistic Regression uses standard scaling inside the pipeline.

**5. Did you look at the test labels?** Honest answer: the Stage 3 exploratory analysis computed label-conditional statistics (purchase rate by month and visitor type, correlation with Revenue, box-plots by class) on the whole cleaned data set, which includes rows later held out as the test set. No cleaning rule or feature definition was derived from them, and no model decision used test labels, but the test set was therefore not completely label-blind. This is documented as a limitation.

## Features
**6. Which features matter?** In the final model: ExitRates, time on product pages (raw and log), BounceExitGap, average time per page, number of product pages, BounceRates, product-page share (dashboard "Features" tab). Importance is impurity-based, computed on training data, and is not causal.

**7. How did you avoid leakage in feature selection?** Selection (correlation filter, mutual information + Random Forest importance, top 20) is a step of the pipeline, so in every cross-validation fold it is fitted on the training part only. Scaling/encoding are also inside the pipeline.

**8. What is the PageValues problem?** PageValues is a Google Analytics page-level value computed from purchases (value of pages visited before a transaction). It is not a copy of the label (959 non-buyers have PageValues > 0 and 298 buyers have 0 in the training data), but we cannot show that it would be available at prediction time or that the session's own purchase is excluded. Therefore the primary scenario E2 removes it; R (with it) is secondary; E4 also removes ExitRates and BounceRates. With PageValues AP is about 0.75, without it about 0.38.

**9. Is PageValues leakage?** Not proven and not excluded. Direct target leakage (own outcome copied) is not supported by the data; temporal leakage or unavailability at prediction time remains unresolved. A strong feature is not automatically leakage, and being in the data does not make it available.

## Models and mathematics
**10. Explain Random Forest.** B = 500 decision trees, each trained on a bootstrap sample and, at each split, a random subset of √p features. Each tree splits to maximise Gini gain Δ = i(t) − (n_L/n_t)i(t_L) − (n_R/n_t)i(t_R) with i(t) = 1 − Σp_k². The forest score is the average of the trees' leaf class shares. Averaging lowers variance: Var = ρσ² + (1−ρ)σ²/B.

**11. Why does averaging help?** Individual deep trees have low bias and high variance; averaging B partly decorrelated trees reduces variance without increasing bias much; random feature subsets reduce the correlation ρ.

**12. What do class weights do?** w_c = n/(2n_c): buyers ≈ 3.2, non-buyers ≈ 0.59. They make the rare class count more in the impurity and leaf shares. As a side effect the scores are not calibrated probabilities.

**13. Why these four models?** Logistic Regression (linear, interpretable baseline), Decision Tree (single interpretable tree), Random Forest (bagged trees), CatBoost (gradient boosting with native categorical handling). The brief requires at least one comparison model.

**14. How do Logistic Regression and boosting differ from Random Forest?** LR: p = σ(w·x + b) with penalty ½‖w‖² (C is the inverse strength), cannot model interactions. Boosting builds trees sequentially, each fitting the errors of the previous ones; the forest builds independent trees in parallel and averages.

**15. Why was Logistic Regression's C search extended?** In Stage 6 the best C = 0.01 was the smallest tested value in all folds (a grid-boundary signal). With an 11-value grid from 0.0001 to 10 the best C is interior in all folds (0.003–0.3 depending on scenario); performance changed by ≤ 0.004 AP, so the ranking is unchanged. The old truncated grid was not used for the final comparison.

## Validation
**16. What is nested cross-validation and why?** Outer 5 folds estimate performance; inside each outer training part, 3 inner folds choose hyper-parameters and the threshold. The outer validation fold never influences tuning, so the estimate is not biased by tuning on the same data. Caveat: we then used the outer results to compare models/scenarios, so they are mildly optimistic — hence the separate single test evaluation.

**17. How was the threshold 0.45 chosen?** By maximising F1 on inner out-of-fold predictions of the full training portion for the frozen final model. It was not tuned on the test set. (Per-fold thresholds in cross-validation averaged 0.53.)

**18. Why Average Precision as the primary metric?** It summarises the precision–recall trade-off for the rare positive class and is threshold-free; chance level equals the base rate 0.156.

## Results
**19. Final test results?** Average Precision 0.373, ROC-AUC 0.786, F1 0.425, precision 0.310, recall 0.673; confusion matrix TN 1,488, FP 571, FN 125, TP 257 (threshold 0.45). Cross-validation (E2, Random Forest): AP 0.380 ± 0.027, ROC-AUC 0.779 ± 0.014, F1 0.428 ± 0.017.

**20. Is that good?** Moderate: AP is 2.4× the base rate, ROC-AUC 0.79. At threshold 0.45 about 2.2 false alarms occur per true buyer. With PageValues (secondary scenario) cross-validation AP is about 0.75, but that result cannot be claimed as real-world performance.

**21. Why Random Forest and not CatBoost?** They are practically tied (AP 0.380 vs 0.374; difference 0.006 with fold sd 0.014). Random Forest was chosen on the pre-written tie-break rule: about 6× cheaper tuning, only scikit-learn, stable hyper-parameter family, higher recall. CatBoost has slightly higher precision and ROC-AUC (0.781 vs 0.779); it would have been equally defensible.

**22. Why are Logistic Regression and Decision Tree worse?** In E2 both are about 0.05–0.065 AP lower than RF/CatBoost in all 5 folds. The linear model cannot capture interactions; a single tree has high variance. Their search budgets were exhaustive, so this is not a budget artefact.

**23. Are the models compared fairly?** Same folds, features, pipeline, class weighting and tuning metric; but search budgets differ (LR 11/11, DT 12/12, RF 12 of 18, CatBoost 12 of 27) — documented.

## Limitations and deployment
**24. Can it predict during a live session?** Not validated. The data are whole-session totals (page counts, durations), so there is no record of a session's state at an earlier time. Real-time use would need partial-session data.

**25. Are the scores probabilities?** No. Class weights distort them; they rank sessions and, with the 0.45 threshold, give a yes/no decision. Calibration (e.g. isotonic) would be needed to show probabilities.

**26. What would you do next?** Obtain definitions/timestamps for PageValues, ExitRates and BounceRates; collect partial-session data; calibrate scores; choose the threshold from business costs; test time-based validation; try more tuning for all models equally.

**27. What does the dashboard do?** A Flask web dashboard with ten sections: overview, the ten teacher requirements, EDA, features, the model and its mathematics, cross-validation comparison, E2/R/E4 comparison, final test results (metrics, confusion matrix, PR and ROC curves), prediction of a user-entered session with input validation, and limitations. Launch: `python src/dashboard_flask.py`. It only reads saved outputs and the saved model; it never opens the test set.

**28. How is the model reproducible?** Fixed seeds (42), saved fold plans, frozen configuration (`data/stage7/final_config.json`), the rebuild script `src/build_final_model.py` and the saved model `models/final_random_forest.joblib`.
