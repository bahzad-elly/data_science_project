# Random Forest — how it works and how it is used in this project

## 1. From one tree to a forest
**Decision tree.** A tree splits the data repeatedly with questions such as "ExitRates ≤ 0.03?". At a node *t* with class shares p₀, p₁ the **Gini impurity** is
i(t) = 1 − Σₖ pₖ(t)² (0 = pure, 0.5 = most mixed for two classes).
A split sends n_L samples left and n_R right (n_t = n_L + n_R). Its **gain** is
Δ = i(t) − (n_L/n_t)·i(t_L) − (n_R/n_t)·i(t_R).
The tree picks the split with the largest Δ. A leaf predicts the class share of the (weighted) training samples inside it: p̂_b(x) = share of buyers in the leaf that x reaches. One deep tree has **low bias but high variance**: small changes in the data give a different tree.

**Forest.** A Random Forest trains B trees (here B = 500) and averages them:
p̂(x) = (1/B) Σ_{b=1..B} p̂_b(x).
Two sources of randomness make the trees different:
1. **Bootstrap (bagging):** tree b is trained on n rows drawn *with replacement* (about 63 % distinct rows; the rest are "out-of-bag").
2. **Random feature subsets:** at each split only m = √p randomly chosen features are considered.

**Why averaging helps.** If trees have variance σ² and pairwise correlation ρ, the variance of their average is
Var = ρσ² + (1 − ρ)σ²/B.
More trees shrink the second term; random feature subsets lower ρ. Bias stays about that of one deep tree. This is why a forest is more accurate and more stable than a single tree (confirmed here: RF AP 0.380 vs Decision Tree 0.315 in scenario E2, 5/5 folds).

## 2. Settings of the final model (frozen from inner cross-validation on the training data)
- `n_estimators = 500`, `max_depth = None` (fully grown), `min_samples_leaf = 5`, `max_features = "sqrt"`, `class_weight = "balanced"`, `random_state = 42`.
- Class weights: w_c = n / (2·n_c). With n = 9,764 and 1,526 buyers: buyers 3.20, non-buyers 0.59. Weights enter the Gini impurity and the leaf shares, so rare buyers count more. Consequence: **p̂(x) is a score, not a calibrated probability.**
- Decision rule: predict "purchase" if p̂(x) ≥ 0.45 (threshold chosen to maximise F1 on inner out-of-fold predictions; never tuned on the test set).
- The pipeline fitted on the 9,764 training sessions is: pool of engineered features → in-fold feature selection (21 features) → categorical encoding → Random Forest.

## 3. Feature importance
`feature_importances_` = the total impurity decrease contributed by a feature over all trees, normalised to 1. It is computed on training data, favours features with many distinct values and does not show cause and effect. In the final model the largest are ExitRates, log/raw ProductRelated_Duration, BounceExitGap, AvgTimePerPage (see the dashboard Features tab).

## 4. Strengths and weaknesses for this problem
+ Handles skewed durations and non-linear/interaction effects without scaling; robust, few settings.
+ Cheap to tune here (≈ 7 minutes for 12 candidates × nested CV) compared with CatBoost (≈ 50 minutes).
− Less compact/interpretable than one tree; scores need calibration to be read as probabilities; slower to predict than a linear model; no extrapolation beyond the training range.

## 5. Comparison with the other models (intuition)
- **Logistic Regression:** one linear boundary, sigmoid(w·x + b), L2 penalty ½‖w‖²; cannot capture interactions → lower AP.
- **Decision Tree:** one tree → high variance → lower AP.
- **CatBoost:** trees built one after another, each correcting the errors of the previous ones (gradient boosting, ordered target statistics for categories). Same accuracy as Random Forest here, ≈ 6× more tuning time.
