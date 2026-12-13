# Project Decisions and Execution Report

Project: Online Shoppers Purchase-Intention Prediction (binary classification, target `Revenue`).
This file is the running log of decisions. Stages 1–4 were previously reported in Kurdish (`reports/step1…step4_*_ku.md`); they are summarised here and **were not modified**.

---

## Stages 1–4 – summary of what Stage 5 builds on

| Stage | Outcome used by Stage 5 |
|---|---|
| 1 Problem | Predict whether a session ends in a purchase. Imbalanced target ⇒ use ROC-AUC, PR-AUC, F1, Recall, Precision (not accuracy alone). |
| 2 Dataset | UCI *Online Shoppers Purchasing Intention*, 12,330 rows × 18 columns, no missing values, 15.5 % positives. |
| 3 Cleaning | 125 duplicates removed → 12,205 rows (15.63 % positives); `June`→`Jun`; outliers kept; saved `data/shoppers_clean.csv`. |
| 4 Features | 20 features selected (train-only selection, split `test_size=0.2, stratify=y, random_state=42`); saved `data/shoppers_features.csv`, `data/selected_features.csv`. All 20 are numeric or 0/1. The four ID-like columns (`OperatingSystems`, `Browser`, `Region`, `TrafficType`) and the raw `Month`/`VisitorType` strings were **not** in the selected set. |

---

## Stage 5 – Model Development (design only; nothing trained or evaluated)

### 5.1 What was implemented
* `src/step5_models.py` – single source of truth for Stage 6/7: data loader, the shared split, the four unfitted models, preprocessing pipelines, hyper-parameter search spaces and the metric list.
* `data/split_indices.csv` – row indices of the shared train/test split (same split as Stage 4, `random_state=42`, stratified).
* Structural validation only (`python src/step5_models.py`): checks row alignment between the Stage 3 and Stage 4 files, the split sizes (train 9,764 / test 2,441; positive rate 15.63 % / 15.65 %), the data types of the nominal columns, and that the three scikit-learn preprocessors fit and give the expected width. **No classifier was fitted and no performance metric was computed.**

### 5.2 Why these four models
They were approved by the senior ML engineer and form a deliberate ladder of complexity, which makes Stage 7 interpretable:

| Model | Role in the study |
|---|---|
| Logistic Regression | Linear, interpretable baseline. |
| Decision Tree | Single non-linear, rule-based, fully explainable model. |
| Random Forest | Variance-reduced ensemble of trees (bagging). |
| CatBoost | Gradient-boosted trees with native categorical handling (boosting). |

### 5.3 Data representation decisions
**Feature roles**
* *Continuous* (scaled only for Logistic Regression): the 16 non-binary selected features, e.g. `PageValues`, `log_PageValues`, `ExitRates`, `ProductRelated_Duration`, `BounceExitGap`, `AvgTimePerPage` …
* *Binary* (never scaled): `HasPageValue`, `IsNov`, `Season_Autumn`, `Season_Spring`.
* *Nominal* (never treated as numbers; stored as **strings**): `VisitorType`, `Month`, `TrafficType`, `Region`, `Browser`, `OperatingSystems`.

**Two feature views, same for all four models** (`load_data(include_nominal=…)`):
* **A – Stage-4 set only** (20 features). Exactly what Stage 4 delivered.
* **B – Stage-4 set + nominal columns** (26 columns). This is the view in which "handle categorical variables appropriately" and CatBoost's native categorical support are meaningful.

Which view is used for the headline comparison is an experimental choice for Stage 6 (run both, same CV; report both). I did not pick one, because that would require results.

**Class imbalance.** All four models use cost-sensitive weights (`class_weight="balanced"` / CatBoost `auto_class_weights="Balanced"`), applied identically. No SMOTE or other resampling was introduced (forbidden without a separate justified experiment). Weighting is a hyper-parameter-like choice; Stage 6 may run an "unweighted + threshold tuning" ablation.

### 5.4 Per-model architecture and preprocessing

| | Logistic Regression | Decision Tree | Random Forest | CatBoost |
|---|---|---|---|---|
| Continuous | `StandardScaler` | passthrough | passthrough | passthrough |
| Binary | passthrough | passthrough | passthrough | passthrough |
| Nominal | `OneHotEncoder` (rare/unseen levels grouped, `min_frequency=0.01`) | same | same | **native** `cat_features` (ordered target statistics) |
| Pipeline | `ColumnTransformer → LogisticRegression` | `ColumnTransformer → DecisionTreeClassifier` | `ColumnTransformer → RandomForestClassifier` | `CatBoostClassifier(cat_features=…)` on the raw frame |
| Starting hyper-parameters | `C=1`, L2, lbfgs, `max_iter=2000` | gini, `max_depth=6`, `min_samples_leaf=20` | 300 trees, `min_samples_leaf=3`, `max_features="sqrt"` | 500 iters, lr 0.05, depth 6, `l2_leaf_reg=3`, Logloss, eval AUC |
| Seed | 42 | 42 | 42 | 42 |

All scalers/encoders sit **inside** the pipeline, so in cross-validation they are fitted on training folds only (no leakage). Hyper-parameter grids (`PARAM_GRIDS`) are defined but not executed. Starting values are conventional defaults, not tuned results.

### 5.5 Mathematical foundations

**Logistic Regression.** With input x (scaled continuous + binary + one-hot) it models
P(y=1|x) = σ(wᵀx + b), σ(z) = 1/(1+e^(−z)).
Weights minimise the regularised, class-weighted log-loss
L(w,b) = −Σᵢ cᵧᵢ [yᵢ log pᵢ + (1−yᵢ) log(1−pᵢ)] + (1/2C)‖w‖²,
which is convex, solved by L-BFGS. Each weight wⱼ is a log-odds change per one unit (after scaling: per standard deviation) of feature j; e^(wⱼ) is an odds ratio. Scaling is required so that the L2 penalty treats features equally and the optimiser converges.

**Decision Tree (CART).** Recursively picks the split (feature j, threshold t) that maximises impurity decrease
ΔG = G(parent) − (n_L/n)·G(L) − (n_R/n)·G(R), with Gini G = 1 − Σ_k p_k².
A leaf predicts the (class-weighted) class proportion of its samples. `max_depth` and `min_samples_leaf` bound the complexity (bias–variance control). Invariant to monotone transforms, so no scaling.

**Random Forest.** B trees, each fitted on a bootstrap sample and, at every split, on a random subset of √p features. Prediction: p̂(x) = (1/B) Σ_b p̂_b(x). Averaging B trees with pairwise correlation ρ and variance σ² gives variance ρσ² + (1−ρ)σ²/B, so bagging plus feature subsampling (lowering ρ) reduces variance without increasing bias. Out-of-bag samples give a built-in error estimate.

**CatBoost.** Gradient boosting with symmetric (oblivious) trees. Additive model F_m(x) = F_{m−1}(x) + η·h_m(x); each tree h_m fits the negative gradient of the loss at the current predictions, for log-loss gᵢ = yᵢ − σ(F_{m−1}(xᵢ)) (class-weighted), with L2 leaf regularisation. Two CatBoost-specific ideas:
1. *Ordered target statistics* for categorical features: a category's encoding for row i uses only the target values of rows that precede i in a random permutation, e.g. (Σ_{j<i, cat_j=cat_i} y_j + a·prior)/(count + a). This avoids the target leakage of ordinary target encoding.
2. *Ordered boosting*: residuals for a sample are computed with a model not trained on that sample, reducing prediction shift/overfitting.

### 5.6 Why each model is suitable for this dataset
* **Logistic Regression** – the target is binary; many features are rates/durations with roughly monotone effects (e.g. `PageValues` ↑ → purchase ↑, `ExitRates` ↑ → purchase ↓, seen in Stage 3 correlations); yields interpretable odds ratios and a well-calibrated baseline. Any model that cannot beat it needs to justify its complexity.
* **Decision Tree** – the data contain strong threshold behaviour (`HasPageValue`, `PageValues = 0` vs > 0 is a natural split) and feature interactions (visitor type × month); produces human-readable rules suitable for a dashboard explanation.
* **Random Forest** – robust to the heavy-tailed durations and outliers retained in Stage 3, needs no scaling, captures non-linearity/interactions, and handles redundant features (`PageValues`/`log_PageValues`) well.
* **CatBoost** – tabular data with mixed types and several high-cardinality nominal codes (`TrafficType` has 20 levels); native categorical handling avoids the artificial ordering of integer codes and the width explosion of one-hot; boosting usually performs strongly on tabular data. (This is an expectation from the method, not a result.)

### 5.7 Alternatives considered and why they were not selected
| Alternative | Decision |
|---|---|
| Treat `OperatingSystems/Browser/Region/TrafficType` as numbers | Rejected – the codes have no order or distance; this would invent a false ordinal relationship. |
| One-hot of every category level | Rejected for ID-like columns without grouping – dozens of sparse columns; mitigated with `min_frequency=0.01`. |
| Ordinal / label encoding for linear models and trees | Rejected for the same false-order reason. |
| Target/mean encoding by hand | Rejected – leakage risk; CatBoost's ordered statistics is the safe version. |
| Scaling for tree models | Not needed – splits are invariant to monotone transforms. |
| Scaling binary columns | Skipped – already 0/1 and keeps coefficients readable. |
| SMOTE / under-sampling | Not introduced (restriction); cost-sensitive weights used. Can be a separate, justified experiment later. |
| Class weights only for some models | Rejected – would break fairness; applied to all four. |
| XGBoost / LightGBM / SVM / neural nets | Outside the approved list. |
| Hybrid / stacking model | Explicitly out of scope for Stage 5. |
| Dropping `log_*` duplicates for Logistic Regression | Not done now (Stage 4 output preserved); L2 regularisation tolerates collinearity. Can be tested in Stage 6. |

### 5.8 Fairness set-up prepared for Stages 6–7
Same rows and split (`_split_positions` (now private, see 5.13-F), `data/split_indices.csv`), same feature views, same `StratifiedKFold(5, shuffle, seed 42)` (`CV`), same imbalance treatment, same seed, same metric families (see 5.10 C4), preprocessing fitted inside pipelines. The test set stays untouched until the single final evaluation (see 5.10).

### 5.9 Environment note / open item
* scikit-learn 1.10.0 is installed. `LogisticRegression` in this version no longer accepts `penalty=`; L2 is the default and is used.
* **CatBoost 1.2.10** is installed. Validation: `build_models` returns all four models for both feature views, and a CatBoost `Pool` built from the training split recognises the six nominal string columns (indices 20–25) as categorical. The CatBoost model is **not fitted**.

### 5.10 Revision 1 (after senior-engineer review) – corrections to the Stage 5 plan

**C1. Test-set protection (supersedes the earlier Stage 6 description, which said all models would be evaluated on the held-out test set – that was wrong).**
* Stage 6 (training, cross-validation, hyper-parameter tuning, threshold selection) uses **the training portion only**, via `load_train_raw()` (primary) / `load_baseline_train()` (baseline) – training rows only.
* Stage 6 does **not** score any candidate on the test set.
* Stage 7 selects the final model from **validation evidence** (cross-validation on the training portion) first.
* Only then is the one selected model fitted on the full training portion and evaluated **once** on the untouched test set via `get_final_test_data("<model name>")`. The function writes `data/test_set_access_log.txt` and refuses a second call, so reuse is visible and blocked in code. (The log file does not exist yet; the test set has not been opened.)
* No feature selection, tuning, threshold or experiment decision may use the test set.

**C2. Class-weight experiment E1 (prepared, not run).** `build_models(X, weighted=True/False)` switches class weights for **all four models together** (`class_weight="balanced"|None`; CatBoost `auto_class_weights="Balanced"|None`). Held identical across R (weighted) / E1_unweighted: rows, split, features, preprocessing, `StratifiedKFold(5, seed 42)`, random seeds, `PARAM_GRIDS`, metrics, threshold policy. Each variant is tuned separately with the same grid. Both variants are compared on probability-based metrics first and on threshold-based metrics only after the threshold policy has been applied to each (an unweighted model is not penalised for a default 0.5 cut-off). No resampling.

**C3. PageValues experiment E2 (prepared, not run).** `load_data(use_pagevalues=False)` removes the PageValues family (`PageValues`, `log_PageValues`, `HasPageValue` – the only Stage-4 features derived from it); everything else is identical to the reference configuration. All four models are run with and without it.
* *Why this is an open question, not a verdict.* In Google Analytics, "PageValue" is the average value of a page that the user visited before completing an e-commerce transaction. The original dataset documentation does not say (i) whether it is computed from the same session's outcome or from historical data, nor (ii) at what moment of the session it is available. It was the strongest signal in Stages 3–4, which is exactly why it must be examined, not assumed fine and not assumed leaky.
* *Availability investigation (to be done and written down before Stage 6 conclusions):* (a) intended prediction time – while the visitor is still browsing (real-time intervention, e.g. discount pop-up) or after the session (retrospective analysis/reporting); (b) whether the source system can supply PageValues at that time; (c) descriptive check of how it behaves with the target (e.g. share of sessions with PageValues > 0 in each class) – a data description, not a model metric; (d) the same questions for `BounceRates` and `ExitRates`, which are also page-level GA aggregates and may be session-final.
* *Decision rule:* if the intended use is real-time prediction **and** PageValues is not available then, the "without" results are the valid ones for that use; if it is retrospective or PageValues is available at prediction time, the "with" results are valid. The dashboard/presentation must state which scenario each reported number belongs to. Both are reported either way.

**C4. Metrics – two separate families (`PROB_METRICS`, `THRESHOLD_METRICS` in the code).**
| Family | Metrics | Depends on a cut-off? | Used for |
|---|---|---|---|
| Probability-based | Average Precision (PR-AUC) – **primary**, ROC-AUC – secondary | No (uses predicted probabilities / ranking) | hyper-parameter tuning, model ranking, experiments E1–E3 |
| Threshold-based | Precision, Recall, F1, Balanced Accuracy | Yes (needs p ≥ t) | describing the operating point after a threshold is fixed |

Average Precision is primary because it reflects the minority (purchase) class under a 15.6 % base rate; ROC-AUC can look optimistic when negatives dominate. The two families are never merged in one ranking.

**Threshold selection (`THRESHOLD_POLICY`).** Data: training portion only, using out-of-fold predicted probabilities from the shared 5-fold CV. Criterion: the threshold on a 0.01–0.99 grid that maximises F1 on the pooled OOF probabilities, same rule for every model and experiment. It is chosen after hyper-parameters are fixed and frozen before any test-set use. For the Stage 7 comparison table the threshold is chosen **inside** each outer fold (nested CV: inner OOF on the outer-training part, scored on the outer-validation part) to avoid an optimistic bias; the plain pooled-OOF threshold is used only for the final model's operating point. If the business context later states unequal costs of false positives/negatives, the criterion can be changed to a cost-based one – but still on training/validation data only.

**C5. Experiment layout.** Superseded and corrected by 5.11-C (R is shared, so there are 4 distinct configurations × 4 models = 16 tuned model-configs; the earlier text said 5, which double-counted R).

### 5.11 Revision 2 – methodology clarifications (no training, no metrics, test set not accessed)

#### A. Nested cross-validation – exact procedure (`NESTED_PROCEDURE`, `TUNING`, `outer_folds`, `inner_cv` in `src/step5_models.py`)
Data: the training portion only (9,764 rows). The outer folds are fixed once (`StratifiedKFold(5, shuffle, seed 42)`) and saved in `data/cv_folds.csv`.

For each outer fold k = 0…4, with T_k = outer-training rows (≈7,811) and V_k = outer-validation rows (≈1,953):
1. **Inner tuning (T_k only).** Inner `StratifiedKFold(3, shuffle, seed = 42 + k)` over T_k. Candidate hyper-parameters come from `PARAM_GRIDS`; every model gets the same budget: the full grid if it has ≤ 12 candidates, otherwise 12 candidates sampled with `random_state=42`. The best candidate is the one with the highest mean inner **Average Precision**. Scalers/encoders are inside the pipeline, so they are fitted on the inner-training part only.
2. **Inner threshold (T_k only).** With the winning hyper-parameters, the inner out-of-fold probabilities on T_k are pooled and the threshold t_k is the value on the 0.01–0.99 grid that maximises F1 on them.
3. **Refit.** The winning configuration is fitted on all of T_k.
4. **Freeze.** Model, hyper-parameters and t_k are fixed.
5. **Assess.** The frozen model predicts probabilities on V_k **once**. Average Precision and ROC-AUC are computed from these probabilities; Precision, Recall, F1 and Balanced Accuracy are computed after applying t_k.
Results are averaged over the 5 outer folds (mean ± sd).

**Confirmation that V_k stays untouched:** V_k is not used for fitting, scaling/encoding, hyper-parameter choice, threshold choice, early stopping (CatBoost early stopping on V_k is not allowed; a fixed number of iterations is used) or any comparison until step 5 of its own fold; its result never feeds back into any later fold's tuning. This is enforced structurally by `verify_cv_design()`, which checks (without fitting any model): outer validation folds partition the training portion and are pairwise disjoint; no training/validation row belongs to the test set; inner folds are subsets of T_k and never contain V_k rows; outer folds are identical for all models and experiments. It also confirmed the stratification (validation positive rate 15.6 % in every fold). One residual caveat is in B below (feature selection happened before this loop).

**Final model.** After Stage 7 selects a model/configuration from the nested results, hyper-parameters are chosen by an ordinary (non-nested) CV on the whole training portion, the threshold from its out-of-fold probabilities, the model is refitted on the whole training portion, and the test set is used once. The nested numbers estimate the performance of the *whole tuning procedure*, not of that single refitted model.

#### B. Stage 4 feature selection and the validity of the CV scores
**What Stage 4 actually did.** (i) Correlation filter (|r| > 0.95) – uses features only, no labels. (ii) Mutual Information and Random-Forest importance – **use the labels of all 9,764 training rows**. (iii) Keep the top 20 / RF importance ≥ 0.01. Therefore every outer-validation fold V_k contributed labels to the choice of the 20 features.

**Consequence.** The CV/nested-CV scores are *optimistically biased*; the size of the bias is **unknown and has not been quantified**. It is probably small relative to the fold-to-fold noise (20 of 51 candidates kept, ~9.8 k rows, a few dominant features), but "probably" is not evidence. Additional, smaller leaks of the same kind: the RF-based ranking may mildly favour tree models over Logistic Regression; and the Stage 3 EDA and the design of features such as `IsNov`/`Season` were informed by label-conditional summaries (monthly purchase rates, correlations) computed on the **whole** cleaned data set, which includes the test rows. Their effect on the test estimate is expected to be small but the test set is therefore not label-blind in the strictest sense – this will be stated in the final report. TrafficGroup's top-5 levels were chosen from whole-data frequencies (no labels).

**Can the selection be repeated inside each outer training fold?** Yes in principle: steps (i)–(iii) are deterministic code. It was *not* done, because (a) the 51-feature candidate matrix was not saved – only the selected 20 – so Stage 4's engineering code would first have to be refactored into a function (a change to completed work), and (b) selection would be re-run 5 times (nested: also inside each inner loop for strictly clean tuning), so each fold could end up with different features.

**Decision (superseded by 5.12):** the in-fold option below was approved. `FEATURE_SELECTION_MODE = "in_fold"` is now primary; the fixed Stage-4 features are kept as a documented *baseline* only, and its estimates keep the label "optimistically biased (magnitude unquantified)". The paragraphs in this section describe the situation *before* that approval.

**Option (now approved and implemented, see 5.12).** Refactor Stage 4 into a function that builds the 51-feature pool, wrap it as the first step of every pipeline, and use it as the primary comparison; keep fixed-Stage-4 as a baseline. The difference on the same folds estimates the selection bias.

**Related flaw in E2 (disclosed; corrected in 5.12-C).** The Stage 4 selection was made *with* PageValues in the pool. Removing the PageValues family afterwards keeps the other 17 selected features but never reconsiders features that were left out only because PageValues made them redundant. The "without PageValues" arm is therefore slightly handicapped. In-fold selection would fix this (selection re-run without the PageValues family). Also, in view B the six nominal columns were never part of Stage 4 selection, so the view-B vs view-A comparison (E3) is not symmetric in selection treatment.

#### C. Experiment fairness – reference configuration and one-factor changes
`check_one_factor_design()` asserts the table below from the code (it passed).

| Config | Feature view | PageValues family | Class weights | Columns | Changed vs R |
|---|---|---|---|---|---|
| **R** (reference) | B (20 + 6 nominal) | with | weighted | 26 | – |
| E1_unweighted | B | with | **unweighted** | 26 | class weights only |
| E2_without_pagevalues | B | **without** | weighted | 23 | PageValues family only |
| E3_view_A | **A (20 only)** | with | weighted | 20 | feature view only |

Each experiment is compared with R (E1: R vs E1_unweighted; E2: R vs E2_without_pagevalues; E3: R vs E3_view_A). R is tuned once and shared, so there are 4 distinct configurations × 4 models = 16 tuned model-configs.

**Same folds and comparable conditions within each experiment** (verified structurally by `verify_cv_design()`): every model and every configuration uses the same rows, the same outer folds (same indices, saved in `data/cv_folds.csv`), the same inner-fold seeds, the same seed (42), the same search budget (≤ 12 candidates), the same primary tuning metric (Average Precision) and the same threshold rule. Experiments change only columns or the weight flag, never rows.

**What is comparable but not identical (stated openly).** (1) Representation differs by model by necessity: scaling and one-hot for Logistic Regression, one-hot for the trees, native categorical handling for CatBoost – the *information* is the same, its encoding is model-appropriate. (2) The size of the search space differs; exact numbers of evaluated candidates are in 5.12-D. (3) Class weights change what a probability means (calibration), not the ranking-based metrics' definition; the threshold policy is applied identically. (4) The E2/E3 caveats from B apply.

### 5.12 Revision 3 – in-fold feature selection, target-informed-feature audit, corrected E2, search budget, validation
(No classifier was fitted, no hyper-parameter tuned, no metric computed, test set not accessed and test labels masked in every check. `data/test_set_access_log.txt` does not exist.)

#### A. In-fold feature selection (new `src/feature_pool.py`; `step4_features.py` and all Stage 1–4 outputs untouched)
* **`PoolBuilder`** rebuilds Stage 4's 51-column candidate pool from the cleaned data. It uses only label-free rules. The only thing it learns from data is the set of the 5 most frequent `TrafficType` levels, learned in `fit()` from the rows it is given (frequency, no labels). Month / visitor-type / season category lists are fixed constants, so no held-out row can change the column set. In view B the six nominal columns are appended and are never subject to selection.
* **`InFoldSelector`** is the only component that reads labels before the classifier. It applies the same three rules as Stage 4 (|corr| > 0.95 filter, which uses no labels → Mutual Information + Random-Forest importance, with the same estimator settings → top 20 by combined rank or RF importance ≥ 0.01) to **whatever rows it is fitted on**. It refuses missing labels. Results are cached by a hash of (rows, labels, columns, scorers): this only saves time, since the four models and all hyper-parameter candidates share the same selection for the same training subset.
* **Pipelines (primary):** `build_infold_models(include_nominal, use_pagevalues, weighted)` returns `PoolBuilder → InFoldSelector → preprocessing → classifier` for all four models (CatBoost keeps native categorical columns). Because the selector is inside the pipeline, cross-validation re-fits it on every inner-training part and on every outer-training part T_k; V_k labels are never used for selection. The nested procedure in 5.11-A is amended accordingly (`NESTED_PROCEDURE` in the code).
* **Baseline:** the original fixed Stage-4 20 features (`load_data` / `build_models`) are kept unchanged as the documented `fixed_stage4` baseline. Planned use in Stage 6: run the baseline at least for R; the in-fold − fixed difference on identical folds is an empirical estimate of the Stage-4 selection bias.
* **Reproducibility bug found and fixed.** While validating, the rule that merges the two rankings produced a different *order* of the selected features between Python processes when scores tied (it sorted a Python `set`, whose order depends on per-process string hashing). The selected *set* never changed, but column order can influence tree/forest and CatBoost results. Ties are now broken by column name. Stage 4's saved `selected_features.csv` shows one arbitrary tie order; it is the same set of 20 features and was left untouched.

#### B. Audit of target-informed features (what was learned from the full data set)
Traced in `src/step4_features.py` (lines cited) and the Stage 3 script.

| Item | How it was created | Labels used in the definition? | Other full-data information | Handling now |
|---|---|---|---|---|
| `IsNov` (line 27) | `Month == "Nov"` | **No.** The code never reads `Revenue` before the split. Idea source: calendar/domain assumption ("Black Friday", code comment) plus the Stage 2 session counts by month (Nov = 2,998 sessions, a volume, not a purchase rate). | The Kurdish Stage 4 report calls November "the highest-purchase month". **That claim was not computed from any label statistic I inspected and is unverified; treat it as unsupported.** Stage 3 also wrote `figures/02_month.png` (purchase rate by month, whole cleaned data incl. test rows); I did not consult it when defining `IsNov`, but it exists. | Calendar rule kept as a *candidate*; whether it survives is decided in-fold from training labels only. The raw `Month` column (view B) carries month information anyway, learned from training folds only. |
| `Season_*` (lines 25–26) | fixed mapping Feb/Dec→Winter, Mar/May→Spring, Jun–Aug→Summer, Sep–Nov→Autumn | **No** – a calendar rule. | – | Same. That `Season_Autumn` and `Season_Spring` were *among the 20 selected* was a label-based outcome of Stage 4's selection on the full training split; that outcome is no longer used in the primary evaluation (selection re-run in-fold). |
| `HasPageValue` (line 19) | `PageValues > 0` | No (fixed rule). | The decision to create it was probably informed by (a) zero-inflation of `PageValues` (label-free: 75th percentile = 0) **and** (b) Stage 3's finding that `PageValues` has the strongest correlation with `Revenue`, computed on the whole data. Judged: mildly label-informed *idea*, label-free *definition*. | Candidate only; removed together with its family in E2. |
| `log_*`, ratios/shares, `BounceExitGap`, `Avg*` | fixed formulas | No | Motivated by skew/outlier counts (label-free) | Candidates. |
| `TrafficGroup` | top-5 `TrafficType` levels | No | Frequency counted on the **whole** data, including test rows (feature distribution only) | Now learned in `PoolBuilder.fit` on the training subset only. |
| One-hot category lists | taken from the data | No | included test rows' categories | Fixed constants. |
| Correlation filter, top-20 / RF ≥ 0.01 constants | features only; constants chosen a priori | filter: No; MI/RF: **Yes** | – | Re-run in-fold. |
| Stage 3 cleaning/EDA | duplicate removal, `June→Jun`, outlier flagging | Duplicate removal compares whole rows (target column included); the rest is label-free | The EDA (correlations with `Revenue`, purchase rate by month and visitor type, box-plots by class, class balance) was computed on the **whole** cleaned data including the test rows. No cleaning rule depends on those results; they shaped the narrative and, plausibly, the feature ideas above. | Cannot be undone; documented. Because it touched test rows' labels in an exploratory way, the final test estimate is *nearly* clean, not strictly label-blind. |

Conclusion: no engineered feature is *defined* from target statistics, so none had to be excluded. The label-dependent step was the **selection**, which is now nested. The residual exposure is exploratory (Stage 3 EDA and the ideas it suggested) and is listed in the concerns below.

#### C. E2 corrected
For `E2_without_pagevalues`, `PoolBuilder(use_pagevalues=False)` removes `PageValues`, `log_PageValues` and `HasPageValue` **before** selection, so the pool has 48 instead of 51 candidates and selection is re-run on it in every fold with exactly the same procedure, folds, scorers and thresholds as R. Nothing else in the pool is derived from PageValues. This removes the earlier handicap (features left out because PageValues had made them redundant can now be selected).

#### D. Search budget – exhaustive vs sampled (`candidate_list`, `search_summary`; list saved to `data/search_candidates.json`)
* **Exhaustive** = every grid point is evaluated. **Sampled** = when the grid has more than 12 points, 12 distinct points are drawn without replacement with `np.random.RandomState(42)` and kept in grid order. The list is fixed once and reused for every inner and outer fold of every experiment; it is identical in every run (checked in 3 separate processes). Sampled search finds the best of the sampled points, not necessarily the best of the grid.

| Model | Grid points | Candidates evaluated | Mode | Coverage | Inner fits per experiment (candidates × 3 inner × 5 outer) |
|---|---|---|---|---|---|
| Logistic Regression | 4 | **4** | exhaustive | 100 % | 60 |
| Decision Tree | 12 | **12** | exhaustive | 100 % | 180 |
| Random Forest | 18 | **12** | sampled | 66.7 % | 180 |
| CatBoost | 27 | **12** | sampled | 44.4 % | 180 |

Hence the budgets are *not* equal: LR evaluates 4 candidates, the others 12, and only LR and the Decision Tree are searched exhaustively. Each inner fit includes the (cached) in-fold selection. Counts here are the numbers produced by the code, not estimates.

#### E. Structural validation (`python src/step5_models.py`; all passed, repeated in 3 processes)
| Requirement | How it is checked |
|---|---|
| No outer-validation labels enter feature selection | For each of the 5 outer folds, every label outside T_k is replaced by NaN, then pool + selector are fitted through spy scorers that record the rows/labels they are handed: scorer input rows == T_k exactly, no NaN, no overlap with V_k. |
| Inner folds likewise | 15 inner selections (5 × 3): scorer input rows == inner-training rows; V_k and inner-validation labels poisoned. |
| No test rows in selection or CV | Train/test split equals `data/split_indices.csv`; test labels are NaN in every check; no fitted component's `fit_index_` intersects the test index; outer/inner folds are subsets of the training portion. |
| Guard is live | Passing a NaN label to the selector raises. |
| E2 excludes the whole family before selection | Pool columns and the columns handed to the scorers contain no name with "PageValue" in all 20 selector fits; in R the three columns are present. |
| Pool statistics learned from the training subset only | Top-5 traffic levels in every fold equal an independent recomputation on T_k. |
| Identical outer and inner fold assignments for all models | One hash of the complete fold plan (all outer and inner index lists) for 4 experiments × 4 models = 16 combinations: a single value, `130c1be6f523`. *Note: folds are produced from (row ids, labels, seed) and do not depend on the model, so this confirms the design rather than detecting a likely failure.* |
| Equivalence with Stage 4 (nothing fitted) | The rebuilt pool equals Stage 4's saved values for all 20 selected columns; the correlation filter on the training portion leaves exactly the 43 columns of `feature_ranking.csv`; the selection rule applied to the saved MI/RF values returns Stage 4's set of 20 features; and it is invariant to input order. |
| Cache | Same rows + labels → reused; different rows → recomputed. |
| Pipelines build and preprocessors fit | For all 4 experiments, the three scikit-learn pipelines (without the classifier) fit-transform on T_0 with stub scorers and give finite output; CatBoost's pipeline is assembled with native categorical columns (not fitted). Includes view A (no nominal columns). |

**Not executed (by instruction):** the *default* scorers (`default_mi`, `default_rf`, which fit a Random-Forest importance model) and every classifier. They reuse Stage 4's exact calls, but their first real execution will be in Stage 6; a defect there cannot be excluded.

### 5.13 Final pre-Stage-6 audit (code + methodology)
Scope: no classifier fitted, no tuning, no performance metric, test set not accessed. New/changed code: `src/nested_cv.py` (new runner), `src/verify_nested_cv.py` (new dry-run verification), `src/step5_models.py` (test-access hardening, candidate file functions, pipeline-level fairness check). Stage 1–4 scripts, outputs and reports were not modified. A backup of the pre-audit `step5_models.py` is outside the project (temp folder).

**Summary (status after the corrections made in this audit; "was" = status before)**
| # | Item | Status | One-line reason |
|---|---|---|---|
| A | Stage 3 label exposure | **WARNING** | Descriptive label-conditional EDA on all rows incl. test rows; no feature *defined* from labels; test not label-blind |
| B | Feature-selection fitting | **PASS** | Every supervised step is fitted only on the rows given to it; verified for all 20 partitions; default MI/RF scorers still unexecuted |
| C | Nested CV correctness | was **FAIL** → **PASS (data flow)** / WARNING | No runner existed (procedure was prose only); runner written and its data flow verified with spies; real estimators/metrics unexecuted |
| D | Search candidates | **PASS** (consistency, determinism) / **WARNING** (unequal budgets) | File is now generated and re-verified by code; budgets are not equal |
| E | Feature stability | **PASS** | Logging and summary implemented and exercised |
| F | Test-set protection | was **FAIL** → **PASS with WARNING** | Public loaders used to return test rows; now train-only API + guards; test rows still exist in files on disk |
| G | Experiment fairness | **PASS** (+ documented differences) | Pipeline-level parameter diff equals exactly the intended factor |
| H | Prediction-time availability | **WARNING (unresolved)** | Dataset documentation does not settle it; no real-time validation possible with this data |

#### A. Stage 3 label exposure (`src/step3_eda_cleaning.py`, exact lines)
| Line(s) | Operation | Uses `Revenue`? | Effect on data / feature pool |
|---|---|---|---|
| 9 | `df.duplicated().sum()` | all columns incl. target | count only |
| 27 | `drop_duplicates()` | all columns incl. target: only rows identical **including** the label are removed; same-feature rows with different labels are kept | **the only transformation touched by labels** (125 rows removed; the number of same-feature/different-label rows was not measured) |
| 28–32 | `June→Jun`, bool→int, categories | no (`Revenue` only cast to int) | none |
| 34 | `revenue_rate_clean` | yes | printed statistic |
| 39–40 | target bar chart | yes | descriptive, whole data |
| 43–44 | purchase rate by month (`figures/02_month.png`) | yes | descriptive, whole data incl. test rows |
| 46 | purchase rate by visitor type (`03_visitor.png`) | yes | descriptive |
| 49 | correlation of every feature with `Revenue` (`04_corr.png`, log) | yes | descriptive; this is where "PageValues strongest" came from |
| 52 | box-plots of 3 features by class (`05_boxplots.png`) | yes | descriptive |
Lines 12–24 (consistency, `bounce>exit`, IQR outliers) and 28–35 (cleaning) do not use labels. **No cleaning rule, outlier decision or feature definition depends on a label statistic.** The influence on the feature pool is indirect and cannot be proven absent: the idea of `HasPageValue`/log transforms after seeing PageValues dominate the correlation; and the unverified "November = highest purchase month" sentence (5.12-B).
Other label exposure to disclose: Stage 2 inspection printed the full-data class proportions; **earlier structural runs of `step5_models.py` printed the test-set positive rate (15.65 %)** as a stratification sanity check – an aggregate of test labels; no decision used it, and the code no longer reads test labels (see F). `step4_features.py` also created `Xte, yte` (unused afterwards).
**Exact remaining limitations:** (1) the test set is *not* completely label-blind: whole-data label-conditional EDA and the two disclosures above touched it; (2) feature *ideas* may have been influenced by that EDA; (3) these exposures cannot be removed retrospectively; (4) the primary protection is that no model, feature selection, threshold or hyper-parameter will use test labels, and the test set is scored once. The test estimate should be called "nearly clean", never "unbiased".

#### B. Feature-selection implementation (`src/feature_pool.py`: `InFoldSelector.fit`, `PoolBuilder.fit`)
* `InFoldSelector.fit(X, y)` is the **only** place labels are read before the classifier; MI (`default_mi`) and RF importance (`default_rf`) are called on the rows it receives, nowhere else. `PoolBuilder.fit` reads no labels. Both are pipeline steps, so `Pipeline.fit(X_subset, y_subset)` fits them on that subset – this holds for every inner-training part and every outer-training part because `nested_cv.tune_and_freeze` fits every pipeline only on `Xt.iloc[itr]` / `Xt`.
* Dry-run evidence (`verify_model`, per model): 130 (LR) / 370 (others) recorded scorer calls = 65 / 185 selections × 2 scorers; **every call used exactly one of the 20 planned partitions (5 outer-training sets, 15 inner-training sets), with labels aligned and non-missing, and all 20 partitions occurred.**
* Preprocessing / category learning (`verify_preprocessing_fit_on_training_only`): `StandardScaler.mean_` equals the T_0 mean and differs from the T_0∪V_0 mean; one-hot categories equal the categories present in T_0; top-5 traffic levels, pool and selector `fit_index_` equal T_0. CatBoost's ordered target statistics are computed inside the classifier from the rows it is fitted on (by construction; not separately instrumented).
* **Finding fixed during the audit:** my first dry-run check of this point was vacuous (0 recorded calls) because scikit-learn's `clone` deep-copies scorer objects; the spies now record to a shared registry (`SPY_CALLS` in `step5_models.py`) and the check asserts that calls exist and cover all partitions.
* **Not verified:** the real `default_mi` / `default_rf` have not been executed in this stage (they fit a Random-Forest importance model). `default_rf` always uses `class_weight="balanced"`, even in E1's unweighted arm (selection procedure deliberately identical across arms).

#### C. Nested CV correctness (`src/nested_cv.py`)
**Before the audit there was no executable nested-CV code, so the claims in 5.11-A rested on prose.** The runner now implements it with a two-phase API: `tune_and_freeze(Xt, yt, k, …)` receives **only** T_k (V_k is not an argument), `assess(frozen, Xv, yv)` is called only after freezing. Verified by `verify_model` for all four models and all five outer folds with spy components (no classifier, no real metric):
1. **Hyper-parameters use inner CV only:** the chosen candidate equals the argmax of the mean *inner-validation* scores recomputed independently from the event log; all inner fits are on inner-training parts of T_k, all inner metrics see only inner-validation rows of T_k.
2. **Threshold uses inner-training OOF predictions only:** the arrays given to `choose_threshold` equal the best candidate's concatenated inner out-of-fold probabilities on T_k (rebuilt independently), with T_k's labels (length = |T_k|).
3. **Outer-validation data used only for assessment:** within each fold, no event before the single `predict` on V_k touches a V_k row; the order is inner fits → refit on all of T_k → predict on V_k (last prediction) → assessment metric; V_k rows appear nowhere else.
4. **Test set untouched** (F).
Hard-coded design choices: ties between candidates → first in list; threshold ties → smallest threshold.
**Remaining C-warnings:** (i) the inner OOF probabilities come from models trained on 2/3 of T_k whereas the frozen model is trained on all of T_k, so the threshold is transferred to a slightly differently calibrated model (more relevant for class-weighted models and CatBoost); (ii) `default_assess_metrics` / `default_prob_metric` are plain scikit-learn wrappers that have not been executed; (iii) the toy unit test of `choose_threshold` is a logic test, not a result.

#### D. Search candidates (`step5_models.py`: `candidate_list`, `save_search_candidates`, `load_search_candidates`)
* **Finding fixed:** `data/search_candidates.json` had been written by an ad-hoc one-liner, not by project code. It is now generated by `save_search_candidates()` (with seed, numpy version and sampler recorded) and Stage 6 must read it through `load_search_candidates()`, which **asserts the file equals a fresh recomputation** (drift fails loudly).
* **Used = saved:** the dry run passes the loaded lists to the runner and asserts, per model and outer fold, that the parameter tuples seen in the inner fits equal exactly the candidate list.
* **Deterministic:** exhaustive lists use `itertools.product` order; sampled lists use `np.random.RandomState(42).choice(n, 12, replace=False)` (the legacy generator is frozen across numpy versions), sorted; identical in repeated processes; fixed once and reused for every fold and experiment.
* **Unequal budgets – do not claim equal search effort:** Logistic Regression 4/4 (exhaustive), Decision Tree 12/12 (exhaustive), Random Forest 12/18 (sampled, 66.7 %), CatBoost 12/27 (sampled, 44.4 %). Equal numbers of inner fits for three models (180 per experiment) are not equal computational effort, and sampled results are "best of the sampled points".

#### E. Feature stability (`nested_cv.run_nested`, `summarize_stability`, `save_selection_log`)
Stage 6 must save, **per experiment and model**, one record for every selection fit: 5 outer-training fits (`inner = None`) and 15 inner-training fits, each with the full selected list and the training size (`data/stage6/selection_log_<experiment>_<model>.csv`). Since selection does not depend on the model or candidate, the logs of the four models in one experiment must be identical – Stage 6 asserts this. Summary (outer and inner level reported separately): per-feature **selection frequency**; **mean pairwise Jaccard** similarity; selected-set **size** (min/mean/max); **core** features (frequency 1.0) vs **unstable** features; **overlap with the Stage-4 fixed list**. A low mean Jaccard or a short core list is reported as selection instability, not hidden. `summarize_stability` was exercised on a dry-run log; its output with stub scores is meaningless and was not used.

#### F. Test-set protection (not relying on the access log)
**Findings fixed:** the public functions `load_data()`, `load_raw()` and `get_split()` returned all rows including test features and labels; a Stage-6 script could have used them (even by accident, e.g. cross-validating on everything). Changes in `step5_models.py`:
* Loaders that touch all rows are **private** (`_load_all_raw`, `_load_all_baseline`, `_split_positions`). Public API for Stage 6/7: `load_train_raw()` and `load_baseline_train()` (training rows only).
* `assert_train_only(X)` (indices from `data/split_indices.csv`, no features/labels) is called by `nested_cv.tune_and_freeze`, `assess` and `run_nested`; it raises if any test row is present (tested with a test row index).
* `get_final_test_data(name)` is the only public function that returns test rows. It refuses unless `data/final_model_selection.json` exists with `model == name` and `selected_from == "validation"` (to be written by Stage 7), and refuses a second call. Verified: it raises before loading any data and no access log exists.
* The checks no longer print or compute anything from test labels; `split_indices.csv` is no longer rewritten.
* **Static access-surface scan (`test_access_surface`, AST):** functions that can reach rows containing test data: `load_train_raw`, `load_baseline_train` (both slice to training rows), `get_final_test_data` (gated), and `verify_infold_design` (loads features of all rows for a label-free Stage-4 equivalence check and destroys test labels before use). `nested_cv.py` references none of these symbols (asserted).
**Remaining F-warnings:** this is procedural hardening, not a security boundary: `data/shoppers_clean.csv`, `data/shoppers_features.csv` and the other Stage-3/4 files contain the test rows and labels, and any code can read them directly or call a private function. Stage 6 reviewers should check imports.

#### G. Experiment fairness
* `check_pipeline_differences()` compares the actual scikit-learn pipelines (all parameters, step types) of each experiment with R for each of the four models and asserts that the differing parameters are **exactly**: E1 → `clf__class_weight` (LR/DT/RF) or `clf__auto_class_weights` (CatBoost); E2 → `pool__use_pagevalues`; E3 → `pool__include_nominal` (CatBoost additionally `clf__cat_features`, which follows `include_nominal`). Passed.
* Same data partitions and evaluation rules: one fold-plan hash for all 16 (experiment, model) combinations (a structural confirmation: folds depend only on row ids, labels and seed), same inner-fold seeds, same candidate lists, same primary metric, same threshold rule.
* **Model-specific preprocessing (by necessity; same information):** Logistic Regression – `StandardScaler` on continuous columns, one-hot nominal; Decision Tree and Random Forest – no scaling, one-hot nominal; CatBoost – no scaling, nominal columns passed as strings to native categorical handling. These are not experiment factors and are identical across R/E1/E2/E3.
* **Other differences to keep in mind:** the selection step (RF importance with balanced weights) is identical in E1's two arms; the selection result is shared (cached) by R, E1 and E3 because the selector never sees the nominal columns; E3's view A has no nominal columns at all; E2's pool has 48 candidates instead of 51.

#### H. Prediction-time availability of `PageValues`, `ExitRates`, `BounceRates`
Source: the dataset page of the UCI repository (retrieved through a web search during this audit; I could not open the paper): [Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online%2Bshoppers%2Bpurchasing%2Bintention%2Bdataset).
* What the documentation says: the page-count/duration features are derived from the URLs visited and "updated in real time when a user takes an action"; `BounceRates`, `ExitRates` and `PageValues` are metrics "measured by Google Analytics for each page"; `BounceRate` = share of visitors who enter on a page and leave without further requests; `ExitRate` = share of the page's views that were the last in a session; `PageValue` = average value of a page visited before completing an e-commerce transaction. Each session is said to belong to a different user.
* What it does **not** say: whether these three are historical page-level aggregates (computed over earlier traffic) or snapshots taken at the end of the session; whether `PageValue` includes the focal session's own transaction; the time at which a row was captured. Stage 3 also found 175 rows with `BounceRates > ExitRates`, which is impossible for one page's rates under the definitions above, so some aggregation/derivation is involved that is not documented.
* Scenarios: **(S1) retrospective / end-of-session analysis** (explaining or reporting on completed sessions) – all features are plausibly available; results are valid for this scenario. **(S2) real-time prediction while the visitor browses** – the page-count and duration features in this data are *whole-session totals*, so even they would be smaller mid-session; the data contain no partial-session snapshots, so a model trained here cannot be validated for S2, regardless of PageValues. Whether the three GA metrics could be supplied at that moment depends on the shop's analytics set-up and is unknown. **(S3) before the visit** – only month, visitor type, region, browser, OS, traffic type, weekend/special day would exist.
* Not called leakage automatically: PageValues is a legitimate predictor *if* it is computed from information available at prediction time; it becomes target leakage only if it incorporates the same session's transaction. That cannot be decided from the data.
* Consequence for the experiments: E2 (without the PageValues family) is a robustness check, not a simulation of S2. An additional variant "without PageValues, ExitRates and BounceRates" would be a closer proxy for a more conservative scenario; it is **not implemented** and needs your decision. Every reported number must state the scenario it supports (S1 unless stated).
* Descriptive checks of these three features' behaviour with the target are to be run on the **training portion only** in Stage 6.

#### Corrections to earlier statements (found in this audit)
* Kurdish Stage 2 report gives the dataset reference year as 2018; the UCI page lists 2019 (Neural Computing & Applications). Not edited (Stage 1–4 reports are frozen); this is the correction. Stage 4 Kurdish report: see 5.12-B.
* 5.12-D/E mention that the candidate file was "saved"; it was, but not by project code – now fixed (D).
* Earlier text claimed the nested procedure was "enforced structurally by `verify_cv_design()`"; that function only checked fold index sets. The enforcement is now in `nested_cv.py`, verified by `verify_nested_cv.py` (C).

#### Unresolved risks (carry into Stage 6/7)
1. Prediction scenario for PageValues/ExitRates/BounceRates undefined (H); no real-time validation possible; E4 proposal pending your decision.
2. Test set not strictly label-blind (A); report the final test estimate as nearly clean.
3. Real MI/RF scorers, real classifiers, real metric wrappers and the real `run_nested` have never run; defects are possible. Stage 6 should start with a one-experiment, one-model smoke run on the training portion and a check of the first fold's logs before anything else.
4. Threshold learned from 2/3-size inner models is applied to a full-T_k model (C-i).
5. Unequal tuning budgets; sampled search for RF and CatBoost (D).
6. Selection stability unknown until Stage 6; unstable feature sets would weaken interpretation.
7. Test rows remain in project files; protection is procedural (F).
8. Class weights distort probability calibration; the dashboard must not present them as purchase probabilities without calibration.
9. Fixed random split rather than time-based split (one year of data, 10 months).
10. Multiple experiments/candidates → some selection optimism in the best inner scores; mitigated by nested outer assessment, but the outer folds are then also used to compare four models and four experiments (mild).

---

## What remains (corrected)

**Stage 6 – Training and tuning (training portion only, via `load_train_raw()`; runner `src/nested_cv.py`; procedure in 5.11-A):**
1. Write the PageValues availability note (C3) before interpreting any result.
2. For each configuration in `EXPERIMENTS` and each of the four models: the nested procedure with the **primary in-fold-selection pipelines** (`build_infold_models`), candidates from `candidate_list` (4 / 12 / 12 / 12 evaluated), optimised on Average Precision (ROC-AUC reported alongside). Run the fixed-Stage-4 baseline at least for R, and report both.
3. Out-of-fold probabilities → threshold per model/config (policy above), then threshold-based metrics.
4. Save all fold-level results. **No test-set scoring of any candidate.**

**Stage 7 – Comparison and final selection:**
1. Compare the four models on validation evidence: probability-based metrics first, with fold-wise paired differences/confidence intervals, then nested-threshold metrics, then interpretability (coefficients, tree rules, importance/SHAP) and runtime.
2. Interpret E1/E2/E3 and state which PageValues scenario each conclusion applies to.
3. Select the **final model** (and configuration) from this validation evidence alone.
4. Fit it on the full training portion and evaluate it **once** on the test set; report that number as the final generalisation estimate. No further tuning afterwards.
5. (Only if requested and separately justified later: hybrid model, resampling.)

### Remaining methodological concerns
1. **PageValues / ExitRates / BounceRates availability** is unresolved; it may change the problem from "real-time prediction" to "retrospective explanation".
2. **Same-user sessions across folds:** there is no user ID. The UCI description states that each session belongs to a different user over one year, which, if accurate, removes most of this risk (taken from the UCI web page; not verifiable from the data). The 125 exact duplicate rows were removed in Stage 3.
3. **Stage 4 selection bias:** removed from the primary evaluation by in-fold selection; it remains only in the `fixed_stage4` baseline (label: optimistically biased, magnitude unquantified – to be estimated in Stage 6 as the baseline-minus-primary difference). The primary estimates are *not* called fully unbiased either: see items 9–11.
4. **Time structure:** data cover Feb–Dec in one year (10 months, no Jan/Apr). A random split mixes months; a time-based split would test deployment more realistically but was not chosen.
5. **Multiple comparisons:** many tuned configurations raise the chance that the apparent best is partly noise; mitigated by paired fold-wise comparison and the single test-set evaluation.
6. **Class weights alter probability calibration;** probabilities from weighted models are not true purchase probabilities. If probabilities are shown on the dashboard, calibration (e.g. isotonic/Platt on training data) may be needed.
7. **Small data / rare categories:** `VisitorType = Other` (85 rows) and rare `TrafficType`/`Browser` levels are grouped; very small groups are unreliable.
8. **Logistic Regression collinearity** (`PageValues` vs `log_PageValues`, etc.) affects coefficient interpretation, not prediction; consider a reduced set for interpretation only.

9. **Stage 3 EDA saw all labels** (including test rows) and suggested feature ideas (e.g. `HasPageValue`). Exploratory exposure, cannot be undone; the final test estimate is nearly, not strictly, clean.
10. **Unequal tuning budgets** (LR 4 candidates; others 12; RF and CatBoost only sampled) – see 5.12-D. Differences between models partly reflect search effort.
11. **Default selection scorers and all classifiers untested** until Stage 6; in-fold selection multiplies runtime (about 20 distinct selections per experiment plus the final model; cached and shared across models).
12. **Selection stability:** different folds may select different features; Stage 6 should log the selected set per fold and report how stable it is.
13. **Unverified claim in the Kurdish Stage 4 report** ("November = highest purchase month") – see 5.12-B; the file was not edited.

**Awaiting your explicit approval before Stage 6.** Decisions needed: (1) approve the pre-Stage-6 audit corrections; (2) decide whether to add the extra scenario variant "without PageValues, ExitRates, BounceRates" (E4); (3) confirm the Stage-6 smoke-run-first plan.

---

## Stage 6 – Training and tuning (nested CV, training portion only) — EXECUTED

Date of run: 2026-12-13. The test set was **not accessed** (`data/test_set_access_log.txt` does not exist). Stage 1–4 outputs and reports were not changed. Stage 7 has **not** been started.

### 6.1 What was run
- 4 experiments (R, E1_unweighted, E2_without_pagevalues, E3_view_A) × 4 models (LR, DT, RF, CatBoost) = 16 pairs, plus the fixed-Stage-4 baseline `R_fixed_stage4` × 4 models (20 pairs in total). **All 20 completed; failures: none** (`failures.json`, `failures_baseline.json`).
- Outer CV: 5-fold stratified (seed 42) on 9,764 training rows. Inner CV: 3-fold stratified (seed 42+outer fold). Tuning metric: Average Precision (inner CV only). Threshold: argmax-F1 over inner out-of-fold predictions of the outer-training part only. Feature selection (correlation filter, MI + RF importance, top 20) is repeated inside every fold.
- Search budgets (unequal): LR 4/4, DT 12/12 (both exhaustive); RF 12 of 18, CatBoost 12 of 27 (sampled). Differences between models partly reflect search effort.
- Runtime: LR ≈ 9–65 s, DT ≈ 21–97 s, RF ≈ 343–551 s, CatBoost ≈ 600–3,400 s per pair.

### 6.2 Defects found and corrected
1. **CatBoost cloning defect.** In the first run all four CatBoost pairs failed: `Cannot clone object CatBoostClassifier ... modifies parameter cat_features`. The earlier dry run used spy components, so no real CatBoost had been exercised. Fix: `fresh_estimator()` in `src/nested_cv.py` (deepcopy + `set_params` instead of sklearn `clone`). The 12 non-CatBoost pairs from that run were kept, since the base pipeline is never fitted and deepcopy is equivalent to clone for unfitted estimators. The failed log is preserved as `execution_log_run1_catboost_clone_failure.txt`.
2. **Interrupted runs.** Two background runs were killed when sessions ended (`execution_log_run2.txt`, `execution_log_baseline_run1_interrupted.txt`). Nothing partial was used; the runner is resumable and the unfinished pairs were rerun in full.

### 6.3 Results (outer-fold mean over 5 folds; sd of AP ≈ 0.02–0.03)
These are outer-CV results on the training portion. They are **not** an unbiased final estimate: the best configuration and model are chosen from them, and the outer folds are also used to compare 4 models × 4 experiments. The only final estimate will be the single test-set evaluation in Stage 7.

| Experiment | Model | AP | ROC-AUC | Precision | Recall | F1 | Bal. Acc. |
|---|---|---|---|---|---|---|---|
| R | LogisticRegression | 0.673 | 0.921 | 0.608 | 0.754 | 0.672 | 0.831 |
| R | DecisionTree | 0.712 | 0.920 | 0.622 | 0.716 | 0.665 | 0.818 |
| R | RandomForest | 0.752 | 0.934 | 0.645 | 0.746 | 0.692 | 0.835 |
| R | CatBoost | 0.751 | 0.933 | 0.632 | 0.742 | 0.682 | 0.831 |
| E1_unweighted | LogisticRegression | 0.691 | 0.916 | 0.613 | 0.759 | 0.677 | 0.835 |
| E1_unweighted | DecisionTree | 0.710 | 0.920 | 0.637 | 0.710 | 0.671 | 0.818 |
| E1_unweighted | RandomForest | 0.756 | 0.933 | 0.641 | 0.737 | 0.685 | 0.830 |
| E1_unweighted | CatBoost | 0.755 | 0.933 | 0.647 | 0.718 | 0.679 | 0.823 |
| E2_without_pagevalues | LogisticRegression | 0.326 | 0.746 | 0.285 | 0.612 | 0.388 | 0.664 |
| E2_without_pagevalues | DecisionTree | 0.315 | 0.732 | 0.284 | 0.583 | 0.380 | 0.653 |
| E2_without_pagevalues | RandomForest | 0.380 | 0.779 | 0.325 | 0.631 | 0.428 | 0.693 |
| E2_without_pagevalues | CatBoost | 0.374 | 0.781 | 0.338 | 0.591 | 0.429 | 0.688 |
| E3_view_A | LogisticRegression | 0.666 | 0.920 | 0.596 | 0.765 | 0.670 | 0.834 |
| E3_view_A | DecisionTree | 0.711 | 0.918 | 0.630 | 0.717 | 0.669 | 0.819 |
| E3_view_A | RandomForest | 0.745 | 0.931 | 0.626 | 0.754 | 0.684 | 0.835 |
| E3_view_A | CatBoost | 0.748 | 0.930 | 0.630 | 0.729 | 0.676 | 0.825 |
| R_fixed_stage4 | LogisticRegression | 0.673 | 0.922 | 0.602 | 0.762 | 0.672 | 0.834 |
| R_fixed_stage4 | DecisionTree | 0.713 | 0.920 | 0.622 | 0.722 | 0.668 | 0.820 |
| R_fixed_stage4 | RandomForest | 0.752 | 0.934 | 0.637 | 0.756 | 0.688 | 0.837 |
| R_fixed_stage4 | CatBoost | 0.750 | 0.933 | 0.650 | 0.716 | 0.680 | 0.822 |

Full tables with sd: `data/stage6/summary_by_experiment_model.csv`; fold-level: `all_fold_metrics.csv`.

### 6.4 Findings
- **Models (R):** RF and CatBoost are tied (AP difference 0.001 ± 0.008, 3/5 folds); both beat DT by ≈ 0.04 AP (5/5 folds) and LR by ≈ 0.08 (5/5 folds). In ROC-AUC and F1 the gap between models is small (LR is close on ROC-AUC and F1). With unequal budgets and 5 folds, the RF vs CatBoost choice is not settled by this evidence.
- **E2 (PageValues family removed):** the largest effect by far. AP drops by 0.35–0.40 and F1 by 0.25–0.29 for every model, in 5/5 folds. The predictive power is concentrated in PageValues (and the related features that stand in for it). The chosen thresholds also move (≈ 0.55 vs 0.63–0.73), a sign of the weaker ranking. Whether PageValues exists at prediction time therefore decides what the task is (see limitations). In E2 the selection picked 21–22 features and the overlap with the Stage-4 list fell to 0.83.
- **E1 (unweighted):** no consistent effect on AP for DT/RF/CatBoost (|Δ| ≤ 0.003); LR AP rises by 0.018 (5/5 folds) while its ROC-AUC falls by 0.005. Recall is slightly lower for RF/CatBoost. Because the threshold is tuned on F1, class weights matter little for threshold-based metrics. Class weights still distort probability calibration.
- **E3 (nominal columns removed, view B→A):** small and consistent loss in AP (−0.002 to −0.007), mostly within noise; the nominal columns add little.
- **Baseline (fixed Stage-4 features vs in-fold selection):** the difference in AP is between −0.001 and +0.001 for all models. So the feature-selection bias of using the Stage-4 list is **not detectable** here; it is at most tiny, and cannot be separated from noise. Reason (inference, not tested): the selected sets are very stable and the selection is dominated by a few strong features.
- **Selection stability:** mean pairwise Jaccard ≈ 0.87 (R, E1, E3) and 0.85–0.86 (E2); 18–19 of ≈ 20 features are in every fold's selection (core), 5–9 are unstable; overlap with the Stage-4 list is 0.94–0.95 (0.83 for E2). Selection is identical across models by design (selection uses its own scorers); `selection_consistency_across_models.json` is true for all four experiments.
- **Hyperparameters:** LR picked the lowest regularisation value tested, C = 0.01, in all folds of R/E2/E3 (on the grid boundary: a smaller C was never tried; E1 picked C = 0.1 or 1). **Follow-up: see the audit section below – with a wider grid the optimum is interior, so the boundary was a grid artefact.** DT mostly max_depth 7, min_samples_leaf 50. RF and CatBoost were less consistent across folds (several candidates won in different folds), which is expected with near-tied candidates. Full details: `best_hyperparameters_and_thresholds.csv`, `best_hyperparameter_counts.csv`.

### 6.5 Warnings
- `FutureWarning` for the LR parameter `C` (deprecated in sklearn 1.10 in favour of alpha=1/C, same results): 65 per LR pair; benign. No other warnings (`warnings_summary.csv`).
- No NaN or non-finite metrics; the sanity checks (5 folds, thresholds in range, ROC-AUC > 0.5, AP above 0.8× base rate) passed for all pairs.

### 6.6 Limitations that still apply
1. Outer-CV numbers are not an unbiased final estimate (model/experiment choice uses them).
2. PageValues/ExitRates/BounceRates availability at prediction time remains unresolved and documented as a limitation; no conservative scenario was added, as decided. E2 only removes the PageValues family.
3. Unequal search budgets (LR 4/4, DT 12/12, RF 12/18, CatBoost 12/27); LR's best C lies on the grid boundary.
4. The threshold is chosen on inner models trained on 2/3 of the outer-training part and applied to a model trained on the whole outer-training part (a small mismatch).
5. Stage 3 EDA used the labels of all rows including test rows; the test set is nearly, not strictly, label-blind.
6. Class weights distort probabilities; calibration is needed before showing probabilities as purchase chances.
7. Unverified claims in the Stage 4 Kurdish report and the year mismatch in the Stage 2 report (5.12-B) remain; those files were not edited.
8. Differences between RF and CatBoost (and between several candidates) are within fold-to-fold noise.

### 6.7 Saved outputs (`data/stage6/`)
- Per pair, `results/<experiment>__<model>/`: `fold_metrics.csv`, `candidate_results.csv`, `selection_log.csv`, `meta.json`.
- Aggregates: `all_fold_metrics.csv`, `all_candidate_results.csv`, `best_hyperparameters_and_thresholds.csv`, `best_hyperparameter_counts.csv`, `summary_by_experiment_model.csv`, `paired_experiment_effects.csv`, `paired_model_comparison.csv`, `selection_frequency_<exp>_{outer,inner}.csv`, `selection_stability.csv`, `selection_consistency_across_models.json`, `warnings_summary.csv`, `execution_summary.csv`.
- Settings and logs: `run_config.json` (seeds, folds, budgets), `execution_log_run3.txt`, `execution_log_baseline.txt`, `failures.json`, `failures_baseline.json`, plus the preserved logs from the failed/interrupted runs.
- Code: `src/stage6_run.py`, `src/stage6_aggregate.py`, `src/nested_cv.py`, `src/feature_pool.py`, `src/step5_models.py`, `src/verify_nested_cv.py`.

**Stopped after Stage 6; a targeted audit followed (next section).**

---

## Stage 6 — Targeted Scientific Audit: PageValues and Logistic Regression Regularization

Date: 2026-12-13. Scope: two open issues from Stage 6. **The test set was never accessed** (the access log `data/test_set_access_log.txt` does not exist; the new code `src/stage6_audit_lr.py` / `src/stage6_audit_summary.py` use only `load_train_raw()` and were checked with the `test_access_surface` scan). Stage 1–5 outputs, all existing Stage 6 results and logs are unchanged. All new outputs are in `data/stage6_audit/`. Stage 7 was not started and no final model was selected.

### A. Methodology
1. Issue 1: read the dataset documentation (UCI page for the Online Shoppers Purchasing Intention Dataset and the Sakar et al. paper it cites) and the Google Analytics definition of Page Value (Google's legacy Universal Analytics help page and Google Analytics blog "Understanding and using Page Value"); re-read the project's own notes (5.x C3, H); ran a **descriptive check on the training portion only** (9,764 rows) of how PageValues relates to the label; tabulated the existing R vs E2 results on identical folds.
2. Issue 2: inspected the original LR grid and per-fold winners; re-ran the nested CV for LR with an extended C grid in all four experiments, with the same outer folds (plan hash recorded in `run_config.json`), the same inner folds, the same in-fold feature selection and preprocessing inside the pipeline, Average Precision as the tuning metric, and the same threshold rule.

**Limit of the evidence:** I could read the web sources only through search-result excerpts, not in full text, so statements about them are limited to what those excerpts say. The original dataset documentation was not available beyond that.

### B. Issue 1 – PageValues

**What it is (sources):**
- UCI description (as returned by the search): "Bounce Rate", "Exit Rate" and "Page Value" are metrics measured by Google Analytics for each page of the e-commerce site; "Page Value" is "the average value for a web page that a user visited before completing an e-commerce transaction".
- Google Analytics (Universal Analytics) formula, from Google's blog: **Page Value = (Transaction Revenue + Total Goal Value) / Unique Pageviews for the page**. A page gets value **only if it appeared in a session in which the goal or transaction occurred**; otherwise its Page Value is 0. Page Value does not exist in Google Analytics 4.
- Consequence: PageValues is built from purchases. It is a *page-level aggregate over many sessions*, not a property of the focal session alone, but the numerator is purchase revenue.

**What the documentation does not say** (unresolved): the aggregation time window; whether the row's own session (and its own transaction) is inside the aggregation; whether the value is a historical snapshot or computed after the session; how a session-level number is derived from page-level values (the data hold one number per session); and the capture time of the row. The Stage 3 finding of 175 rows with BounceRates > ExitRates (impossible for one page's rates) shows that some undocumented derivation is involved.

**Descriptive check on the training portion (not a model metric):**

| | Revenue = 0 (8,238) | Revenue = 1 (1,526) |
|---|---|---|
| PageValues = 0 | 7,279 (88.4 %) | 298 (19.5 %) |
| PageValues > 0 | 959 (11.6 %) | 1,228 (80.5 %) |

P(purchase | PageValues > 0) = 0.56 versus 0.04 when PageValues = 0 (base rate 0.156). Median PageValues among positive values: 10.1 for non-purchasers vs 22.7 for purchasers. PageValues alone gives AP 0.62 and ROC-AUC 0.86 (univariate, no tuning).

**Interpretation (what it supports and what it does not):**
- If PageValues were *only* the value of the same session's own transaction, every non-purchasing session would have PageValues = 0. Instead 959 non-purchasing sessions have PageValues > 0. So **a pure "own-transaction copied into the feature" leak (direct target leakage) is not supported.**
- If the own transaction were *always* included, every purchasing session would have PageValues > 0. Instead 298 have 0. So universal inclusion of the own transaction is also not supported.
- The pattern fits a page-level aggregate built from sessions that purchased. That does **not** prove it is clean: if the aggregation window includes the focal session, part of the value would carry that session's own revenue (partial target leakage, strongest for rarely visited pages). If the aggregate was computed over the whole year, early sessions would use information from later sessions (**temporal leakage** relative to a real-time deployment). The data contain neither a session ID for the aggregation nor timestamps, so **neither can be tested here.**
- A strong association is not itself evidence of leakage, and its presence in the file is not evidence of availability.

**Classification:**
| Question | Conclusion |
|---|---|
| Direct target leakage (own outcome copied) | Not supported by the data (see above); not strictly excluded. |
| Temporal leakage / availability at prediction time | **Unresolved.** Cannot be settled from the dataset or its documentation. |
| Legitimate predictor available before prediction | **Not demonstrated.** Plausible only if the shop's analytics supply a historical page value that excludes the current session. |

**Prediction scenario.** The data are whole-session totals (page counts, durations) with the final label, so no row represents "the state of a session at time t". A model trained here therefore cannot be validated for mid-session prediction, with or without PageValues. What the data support is: *given a completed session's summary, predict whether it ended in a purchase* (retrospective / session-level classification). Real-time use is an extrapolation.

**Final recommendation (needs your approval; nothing in the pipeline was changed):**
- PageValues is **not shown to be safe** and **not shown to be leaky**: the issue remains unresolved. Do not describe it as leak-free.
- Primary scientific result: **the "without PageValues" scenario (E2)**, because a claim about predicting purchase intention requires that every input be available at prediction time, and for PageValues that cannot be demonstrated (burden of proof lies on inclusion). Report the "with PageValues" scenario (R) as a clearly labelled secondary result valid only if PageValues is shown to be available and free of the focal session's outcome.
- Caveat: E2 is not fully clean either: ExitRates and BounceRates are the same kind of Google Analytics page-level metric and remain in E2 with the same unverified availability. A scenario without all three was declined earlier ("not at this stage"); it remains a documented limitation and is still available as an option.
- Whichever is chosen, every figure on the dashboard and in the presentation must name its scenario.

**Required comparison (existing experiments, not re-run; identical folds).** R and E2 use the same outer folds (same plan hash, same validation sizes), inner folds, in-fold selection, pipelines, tuning and threshold rule; they differ only in the PageValues family (5.x, `check_pipeline_differences`). Files: `data/stage6_audit/pagevalues_with_vs_without.csv` (mean and sd) and `pagevalues_paired_difference.csv`.

| Model | AP with | AP without | ΔAP (without − with, mean ± sd, 5/5 folds lower) | F1 with | F1 without |
|---|---|---|---|---|---|
| Logistic Regression | 0.673 | 0.326 | −0.346 ± 0.026 | 0.672 | 0.388 |
| Decision Tree | 0.712 | 0.315 | −0.397 ± 0.027 | 0.665 | 0.380 |
| Random Forest | 0.752 | 0.380 | −0.372 ± 0.017 | 0.692 | 0.428 |
| CatBoost | 0.751 | 0.374 | −0.377 ± 0.016 | 0.682 | 0.429 |

Without PageValues, ROC-AUC is 0.73–0.78 and AP 0.32–0.38 against a base rate of 0.156: real signal remains (above chance) but is modest. Results from the two settings are never pooled; the model ranking is unchanged in both (RF ≈ CatBoost > DT, LR; without PageValues the DT-vs-LR order flips for AP, within noise).

### C. Issue 2 – Logistic Regression C

**Meaning of C.** scikit-learn minimises ½‖w‖² + C·Σᵢ sᵢ·log-loss(yᵢ, pᵢ) (sᵢ = class weight). C is the **inverse** of regularisation strength (the penalty is ½‖w‖²/C relative to the data term). Small C: strong shrinkage of the coefficients towards 0, simpler, higher-bias model; large C: weak shrinkage, the fit follows the training data (higher variance); C → ∞ is unpenalised LR. It is a scale parameter, so it must be searched on a logarithmic grid, and features must be standardised (they are, for the continuous columns).

**Why a winner at the edge matters.** The tuner can only choose among tested values. If the best is the smallest one tested, the true optimum may lie beyond it, so the search range, not the data, determined the answer, and the reported tuned performance could be understated.

**Original grid:** C ∈ {0.01, 0.1, 1, 10} (4 candidates). Winners: C = 0.01 in 5/5 folds of R, E2 and E3 (lower boundary); E1: 0.1 (4 folds), 1 (1 fold).

**Corrected grid:** C ∈ {0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10} (11 candidates, exhaustive; the original four values are included, so the old results are a subset). Extended in both directions: the old edge needed a lower side; the upper side stays at 10 because the old winners were all ≤ 1 and the inner AP at C ≥ 1 is flat (below).

**Selected C per outer fold** (`lr_best_C_per_fold.csv`):

| Experiment | Folds 0–4 (extended grid) | Old (folds 0–4) | At a boundary? |
|---|---|---|---|
| R | 0.03, 0.03, 0.01, 0.01, 0.01 | 0.01 ×5 | No |
| E1_unweighted | 0.1, 0.1, 0.03, 0.1, 0.3 | 0.1, 0.1, 0.1, 0.1, 1 | No |
| E2_without_pagevalues | 0.003, 0.003, 0.003, 0.01, 0.01 | 0.01 ×5 | No |
| E3_view_A | 0.01 ×5 | 0.01 ×5 | No |

The new lower limit (0.0001) and upper limit (10) were never selected in any of the 20 fold×experiment cases. **Conclusion: the old boundary result was a grid-edge artefact; the extension was justified, and a second expansion is not** (the optimum is interior; the inner AP at 0.0001–0.0003 is clearly worse, and at C ≥ 1 flat).

**Inner AP by C** (mean over the 5 outer folds; `lr_inner_AP_by_C.csv`):

| C | R | E1 | E2 | E3 |
|---|---|---|---|---|
| 0.0001 | 0.610 | 0.613 | 0.285 | 0.605 |
| 0.001 | 0.654 | 0.657 | 0.317 | 0.647 |
| 0.003 | 0.667 | 0.673 | 0.328 | 0.662 |
| 0.01 | 0.671 | 0.685 | 0.328 | 0.666 |
| 0.03 | 0.671 | 0.691 | 0.325 | 0.665 |
| 0.1 | 0.666 | 0.692 | 0.322 | 0.661 |
| 1 | 0.662 | 0.691 | 0.319 | 0.659 |
| 10 | 0.661 | 0.690 | 0.318 | 0.659 |

The curve is a flat plateau near the optimum (R: 0.01 vs 0.03 differ by < 0.001), so the specific winner per fold is partly noise; the practical conclusion is "moderate regularisation, C ≈ 0.01–0.1; very strong shrinkage hurts". A smaller C is not generally better.

**Effect on outer-fold results** (mean of 5 folds; old → extended): R AP 0.6725 → 0.6688, E1 0.6909 → 0.6909, E2 0.3264 → 0.3244, E3 0.6661 → 0.6661; F1 R 0.6724 → 0.6739, E1 0.6771 → 0.6792, E2 0.3879 → 0.3882. All differences are within noise (≤ 0.004). The wider grid did not improve outer performance (the inner choice of 0.03 in two R folds was not better outside), so **LR performance and the model ranking are unchanged**; the correction removes a methodological weakness rather than changing a conclusion. Not claimed: that the extended result is more accurate than the original; only that the search is no longer truncated.

### D. Changes made
- Added `src/stage6_audit_lr.py` (extended-C nested CV), `src/stage6_audit_summary.py` (tables), `data/stage6_audit/` outputs. Appended this section; added one cross-reference sentence to the Stage 6 hyperparameter bullet (6.4) and replaced the "Awaiting approval" line at the end of Stage 6 with a pointer to this audit.
- **Not changed:** `data/stage6/*`, `data/search_candidates.json`, `PARAM_GRIDS` in `src/step5_models.py` (the original LR grid stays as the record of what Stage 6 ran; the extended grid lives only in the audit script), Stage 1–5 files. Not yet decided: whether Stage 7 should use the original or extended LR results (recommendation: the extended ones, as the properly bounded search; the original stay on disk).
- No pipeline default was switched to E2; the primary-scenario choice is a recommendation awaiting your decision.

### E. Files (`data/stage6_audit/`)
`lr_extended/run_config.json`; `lr_extended/<experiment>/{fold_metrics.csv, candidate_results.csv, selection_log.csv}` for R, E1_unweighted, E2_without_pagevalues, E3_view_A; `lr_best_C_per_fold.csv`; `lr_inner_AP_by_C.csv`; `pagevalues_with_vs_without.csv`; `pagevalues_paired_difference.csv`.

### F. Limitations and unresolved uncertainties
1. PageValues availability and window: unresolved from available evidence; leakage neither shown nor excluded. A decisive answer needs the data owners (aggregation window, whether the focal session is included, capture time) or session timestamps.
2. ExitRates and BounceRates have the same unverified status and remain in E2; E2 is a partial, not complete, conservative scenario.
3. The label check on PageValues was done on the training portion with labels; it is descriptive, not a validation.
4. Source text was read through search excerpts, not in full.
5. The extended LR search used a fixed 11-value grid; the inner AP plateau means the chosen C is noisy. Probability compression at very small C coarsens the 0.01-step threshold grid, but the chosen thresholds (0.22–0.66) and the unselected tiny C values show this did not affect the results.
6. All earlier limitations (outer-CV not an unbiased final estimate; unequal budgets for other models; Stage 3 label exposure; threshold transfer mismatch; class weights and calibration) still apply.

**Test set: never accessed.** **Stopped; Stage 7 not started. Awaiting your explicit approval.**

---

## Stage 7 — Model Comparison, Final Selection and Final Test Evaluation

Date: 2026-12-13. Outputs: `data/stage7/`. Code: `src/stage7_e4_run.py`, `src/stage7_compare.py`, `src/stage7_tables.py`, `src/stage7_final.py`. All earlier stages and their outputs are unchanged (no Stage 1–6 file was edited; `data/stage6/`, `data/stage6_audit/` and `data/search_candidates.json` are untouched). Stage 8 / dashboard: **not started**.

### 7.1 Decisions applied (from your approval)
1. **Primary scenario = E2** (PageValues family removed). **R** (with PageValues) = secondary comparison only. **E4** (also without ExitRates, BounceRates and BounceExitGap, which is derived from them) = supplementary. PageValues availability at prediction time is unresolved (audit section), so no number that uses PageValues is presented as the real-world predictive performance.
2. Logistic Regression uses the **extended C grid** (0.0001–10, 11 values) from the audit; the old truncated grid was not used in any Stage 7 comparison.
3. The comparison uses the existing Stage 6 results for DT, RF and CatBoost and the audit results for LR. Identical outer folds (plan hash recorded in Stage 6 and the audit), preprocessing and feature selection inside the pipeline, same tuning metric (AP, inner CV only) and same threshold rule.
4. The selection rule was written to `data/stage7/selection_rule.md` **before** the final model was chosen and before any test-set access. Disclosure: it was written after I had seen the Stage 6 summary numbers (RF and CatBoost nearly tied), so it is an honest but not blind pre-registration.

### 7.2 Reproducibility check and the confusion matrices
Stage 6 saved metrics but not predictions. To obtain confusion matrices and curves without re-tuning, `stage7_compare.py` re-fits each model with the hyper-parameters and threshold that Stage 6 froze for each outer fold (both chosen from inner CV on the outer-training part only), predicts that fold's validation part, and compares with the saved numbers. **The recomputed AP matches the saved AP exactly (max |ΔAP| = 0.0) for all models in E2 and R**, so the new tables are the Stage 6 results, not new ones. Output: `data/stage7/validation/` (fold metrics with confusion counts, out-of-fold probabilities).

### 7.3 Comparison – primary scenario E2 (without PageValues), 5 outer folds, mean ± sd
| Model | Average Precision | F1 | Precision | Recall | ROC-AUC | Balanced acc. |
|---|---|---|---|---|---|---|
| Logistic Regression (extended C) | 0.324 ± 0.028 | 0.388 ± 0.020 | 0.287 ± 0.014 | 0.602 ± 0.056 | 0.745 ± 0.023 | 0.662 ± 0.020 |
| Decision Tree | 0.315 ± 0.016 | 0.380 ± 0.009 | 0.284 ± 0.022 | 0.583 ± 0.054 | 0.732 ± 0.013 | 0.653 ± 0.006 |
| Random Forest | **0.380 ± 0.027** | 0.428 ± 0.017 | 0.325 ± 0.019 | **0.631 ± 0.055** | 0.779 ± 0.014 | **0.693 ± 0.016** |
| CatBoost | 0.374 ± 0.028 | **0.429 ± 0.013** | **0.338 ± 0.015** | 0.591 ± 0.026 | **0.781 ± 0.015** | 0.688 ± 0.010 |

(Base rate 0.156. Thresholds chosen per fold from inner OOF predictions: mean 0.53–0.57.) Full table: `comparison_E2.csv`.

**Confusion matrices** (counts summed over the 5 validation folds, 9,764 sessions, 1,526 buyers; `confusion_matrix_pooled_E2.csv`, `confusion_validation_E2.png`; per-fold mean ± sd in `confusion_matrix_per_fold_E2.csv`):

| Model | TN | FP | FN | TP |
|---|---|---|---|---|
| Logistic Regression | 5,958 | 2,280 | 608 | 918 |
| Decision Tree | 5,962 | 2,276 | 637 | 889 |
| Random Forest | 6,226 | 2,012 | 563 | 963 |
| CatBoost | 6,463 | 1,775 | 624 | 902 |

Pooled out-of-fold curves: `curves_validation_E2.png` (pooled AP: LR 0.320, DT 0.319, RF 0.372, CatBoost 0.369; pooled ROC-AUC: 0.744, 0.732, 0.778, 0.781).

**Paired fold-wise differences (E2, `paired_comparison_E2.csv`; model A − model B):**
| Comparison | ΔAP mean ± sd (folds A higher) | ΔROC-AUC | ΔF1 |
|---|---|---|---|
| RF − CatBoost | +0.006 ± 0.014 (4/5) | −0.003 ± 0.003 (1/5) | −0.001 ± 0.011 (1/5) |
| RF − LR | +0.056 ± 0.025 (5/5) | +0.034 (5/5) | +0.040 (5/5) |
| CatBoost − LR | +0.050 ± 0.018 (5/5) | +0.036 (5/5) | +0.041 (5/5) |
| RF − DT | +0.065 ± 0.029 (5/5) | +0.047 (5/5) | +0.048 (5/5) |
| CatBoost − DT | +0.059 ± 0.025 (5/5) | +0.049 (5/5) | +0.050 (5/5) |
| LR − DT | +0.009 ± 0.019 (3/5) | +0.013 (4/5) | +0.009 (4/5) |

Reading: two clear tiers. {RF, CatBoost} beat {LR, DT} in every fold on every probability metric, by 0.05–0.065 AP. Within a tier the differences are not distinguishable from fold noise (RF vs CatBoost: ΔAP 0.006 vs sd 0.014; LR vs DT: 0.009 vs 0.019).

### 7.4 Secondary comparison – R (with PageValues; valid only if PageValues is shown to be available)
| Model | AP | F1 | Precision | Recall | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (extended C) | 0.669 ± 0.031 | 0.674 ± 0.022 | 0.610 ± 0.036 | 0.755 ± 0.023 | 0.921 ± 0.008 |
| Decision Tree | 0.712 ± 0.020 | 0.665 ± 0.014 | 0.622 ± 0.029 | 0.716 ± 0.039 | 0.920 ± 0.007 |
| Random Forest | 0.752 ± 0.027 | 0.692 ± 0.023 | 0.645 ± 0.031 | 0.746 ± 0.025 | 0.934 ± 0.005 |
| CatBoost | 0.751 ± 0.025 | 0.682 ± 0.014 | 0.632 ± 0.031 | 0.742 ± 0.035 | 0.933 ± 0.006 |
(`comparison_R.csv`, `paired_comparison_R.csv`, `confusion_matrix_pooled_R.csv`.) The tiers and the RF ≈ CatBoost tie are the same as in E2 (ΔAP RF − CatBoost = +0.001 ± 0.008). The consistency of the model ordering with and without PageValues supports the model comparison; the absolute level (AP 0.75 vs 0.38) depends on PageValues, which is why E2 is primary.

### 7.5 Strengths, weaknesses and trade-offs
| Model | Strengths | Weaknesses / trade-offs (from this evidence) |
|---|---|---|
| Logistic Regression | Simple, fast (seconds), interpretable coefficients; extended-C search shows a flat optimum (C ≈ 0.003–0.01 in E2). | Linear: lowest AP/ROC-AUC with RF/CatBoost 0.05 AP higher in 5/5 folds; coefficients affected by collinear features. |
| Decision Tree | Human-readable rules; fast; lowest fold variance of AP. | Lowest or tied-lowest on every probability metric; unstable hyper-parameters across folds (depth 5–10); a single tree is high-variance. |
| Random Forest | Top mean AP, recall and balanced accuracy; robust to skewed durations without scaling; scikit-learn only; tuning ≈ 7–10 min; hyper-parameter family consistent across folds (max_depth 10 in 5/5). | Less compact than a tree; probabilities are not calibrated, and class weights distort them further; precision slightly lower than CatBoost; threshold varies more between folds (sd 0.022). |
| CatBoost | Top ROC-AUC, F1 and precision; very stable threshold (sd 0.011) and fold-to-fold behaviour; native categorical handling. | ≈ 6× slower to tune (≈ 50 min vs ≈ 7 min per experiment here); extra dependency; hyper-parameters differ across folds (depth 4 vs 6); lower recall. |

Search-budget disclosure: LR 11/11 (extended, exhaustive), DT 12/12 (exhaustive), RF 12 of 18 and CatBoost 12 of 27 (sampled, 67 % and 44 % coverage). RF and CatBoost had more tuning effort than LR/DT; the tier gap is therefore partly, but unlikely entirely, a budget effect: the inner AP of LR is flat across 4 orders of magnitude of C, and DT depths 5–10 were all tried.

### 7.6 Final model selection (validation evidence only)
**Selected: Random Forest, in the primary scenario E2.** Applying the pre-written rule:
1. Primary metric: RF has the highest mean AP (0.380), CatBoost is 0.006 lower. This is below the 0.01 tie margin and the leader leads in 4 of 5 folds by less than its own paired sd, so **RF and CatBoost are practically tied**. LR and DT are clearly worse (≥ 0.05 AP, 5/5 folds) and are excluded.
2. Tie-break (a) ROC-AUC: CatBoost +0.003 (negligible; sd 0.003). (b) F1: equal (0.428 vs 0.429); the trade-off is recall (RF 0.631 vs 0.591) against precision (CatBoost 0.338 vs 0.325), with RF flagging 963 vs 902 true buyers at the cost of 237 more false alarms (pooled) – neither is better without a cost for a missed buyer vs a wasted intervention, which the project does not specify. Neither decides alone.
3. (c) Stability: RF's tuned hyper-parameters stay in one family (max_depth 10, leaf 1–5, 300–500 trees in 5/5 folds), CatBoost switches between depth 4 and 6; CatBoost's thresholds are steadier. Mixed. (d) Practical cost: RF is ≈ 6× cheaper to tune and needs only scikit-learn. (e) Interpretability: comparable (feature importances for both; SHAP available for both).
4. RF is chosen because it has the best primary metric, the better recall/balanced accuracy, equal F1, a stable hyper-parameter family and the lower cost, **not because of the 0.006 AP difference**. CatBoost would have been an equally defensible choice; I state that plainly.

Why not the others: **CatBoost** – tied, not worse; lost on cost/dependency and lower recall, not on accuracy. **Logistic Regression** – 0.056 lower AP in 5/5 folds (extended grid, so not due to a truncated C range). **Decision Tree** – 0.065 lower AP in 5/5 folds and the highest fold-to-fold instability in hyper-parameters.

**Final configuration (frozen before the test set was opened; `final_config.json`).** Hyper-parameters and threshold chosen by inner CV on the full training portion (9,764 rows; inner folds seed 42+5, same 12 RF candidates): `n_estimators = 500, max_depth = None, min_samples_leaf = 5, class_weight = balanced`; **threshold 0.45** (from inner out-of-fold predictions); pipeline: in-fold feature selection (21 features selected on the full training portion) → classifier. The inner AP of the 12 candidates ranges only from 0.363 to 0.375, so the exact choice is not meaningful and any neighbouring setting would perform alike. A first attempt to also serialise the fitted model failed (a lambda inside the pipeline cannot be pickled) before the test set was opened; that step was removed and the incomplete file deleted. The final model is recreated deterministically from `final_config.json`.

The final-model selection record `data/final_model_selection.json` was written before the test set was opened (`selected_from: validation`).

### 7.7 Final test-set evaluation (single, untouched 20 % test set)
Procedure: refit on the full training portion (done as part of the freezing step), then the test set was opened once through `get_final_test_data`; the access was logged in `data/test_set_access_log.txt` ("RandomForest"). No tuning, threshold change or model change followed. Test set: 2,441 sessions, 382 buyers (15.6 %).

| Metric | Test value | 95 % bootstrap interval | Validation (E2 RF, 5-fold mean ± sd) |
|---|---|---|---|
| Average Precision | **0.373** | 0.329 – 0.423 | 0.380 ± 0.027 |
| ROC-AUC | **0.786** | 0.764 – 0.807 | 0.779 ± 0.014 |
| F1 | **0.425** | 0.389 – 0.458 | 0.428 ± 0.017 |
| Precision | **0.310** | 0.280 – 0.340 | 0.325 ± 0.019 |
| Recall | **0.673** | 0.623 – 0.721 | 0.631 ± 0.055 |
| Balanced accuracy | 0.698 | – | 0.693 ± 0.016 |

Confusion matrix (threshold 0.45): TN 1,488, FP 571, FN 125, TP 257. Files: `test_results.json`, `test_predictions.csv`, `test_curves_and_confusion.png` (Precision–Recall curve, ROC curve and confusion matrix). Intervals are percentile bootstrap over test rows (1,000 resamples, seed 42) and describe sampling uncertainty of this one test set only.

Reading: the test values agree with the cross-validation estimates (all within about one fold sd), which supports that no meaningful overfitting to the validation folds occurred. The model is a **modest** classifier without PageValues: AP 0.37 against a base rate of 0.156 (2.4×), ROC-AUC 0.79. At the chosen threshold it finds 67 % of buyers, but only 31 % of the flagged sessions buy (precision), i.e. about 2.2 false alarms per true buyer. The recall is higher than in validation because the final threshold (0.45) is lower than the fold thresholds (mean 0.53); this changes the precision/recall balance, not the ranking quality. The F1-optimal rule was applied as designed, not re-tuned on the test set.

### 7.8 Supplementary scenario E4 – also without ExitRates, BounceRates (and BounceExitGap)
Run after the final model was frozen and tested; it is **not** used for selection (stated in the rule). Same folds, in-fold selection (45 selectable candidates plus the 6 nominal columns, after removing the PageValues family, ExitRates, BounceRates and BounceExitGap), tuning and threshold rule; LR with the extended C grid; outputs in `data/stage7/e4/`, tables `comparison_E4.csv`, `paired_comparison_E4.csv`, `confusion_matrix_*_E4.csv`, figures `*_E4.png`. Recomputed AP equals the saved AP exactly (max |ΔAP| = 0).

| Model (E4) | AP | F1 | Precision | Recall | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.313 ± 0.017 | 0.379 ± 0.018 | 0.277 ± 0.010 | 0.600 ± 0.054 | 0.732 ± 0.019 |
| Decision Tree | 0.303 ± 0.027 | 0.370 ± 0.015 | 0.262 ± 0.008 | 0.633 ± 0.067 | 0.724 ± 0.021 |
| Random Forest | 0.360 ± 0.026 | 0.402 ± 0.015 | 0.310 ± 0.028 | 0.583 ± 0.073 | 0.762 ± 0.017 |
| CatBoost | 0.359 ± 0.020 | 0.413 ± 0.018 | 0.309 ± 0.021 | 0.630 ± 0.064 | 0.766 ± 0.017 |

Findings: (i) removing ExitRates/BounceRates costs only a little beyond E2 (RF AP 0.380 → 0.360, CatBoost 0.374 → 0.359; ROC-AUC −0.017 and −0.015), so most of the E2 signal does not come from these two metrics; the remaining predictive information is in page counts, durations, visitor type, month/season and traffic type. (ii) The model ordering is unchanged: {RF, CatBoost} > {LR, DT} by 0.045–0.057 AP in every fold; RF vs CatBoost ΔAP = +0.001 ± 0.009 (tie). The selection of the RF/CatBoost tier is therefore robust across the three scenarios. (iii) The test set was not evaluated on E4 and the final model still uses ExitRates/BounceRates (selected in E2), so the final test result carries their unverified-availability caveat; the E4 numbers give an approximate lower bound for a more conservative reading (AP ≈ 0.36, ROC-AUC ≈ 0.76 in validation). (iv) Search budgets as in 7.5; E4 CatBoost took 3,727 s.

Process note: the E4 driver finished all four models and saved all outputs, but returned a non-zero exit because its final guard asserted that the test-access log did not exist; the log legitimately existed by then (final evaluation). The same guard blocked `stage7_compare.py` for E4. The guards in `stage7_compare.py` were changed to "log unchanged during the run" (verified: log content still exactly `RandomForest`). `stage7_e4_run.py` was left as run (its only effect was the exit code).

### 7.9 Leakage controls, limitations and uncertainties
Leakage controls (all verified in code): preprocessing and feature selection live inside the pipeline and are fitted on training parts only; tuning and thresholds use inner CV only; folds are identical across models and scenarios; the final model's hyper-parameters and threshold were fixed on the training portion; the test set was opened once, after `data/final_model_selection.json` existed, and no result was fed back; `test_access_surface` shows no Stage 7 module other than `stage7_final.py` can reach the test loader.

Limitations:
1. **PageValues / ExitRates / BounceRates availability remains unresolved.** The final model (E2) excludes PageValues but includes ExitRates, BounceRates and BounceExitGap; E4 shows the loss without them is small (≈ 0.02 AP), but the final test number was produced with them. Real-time use is not validated (whole-session totals only).
2. **Modest absolute performance without PageValues** (test AP 0.37, precision 0.31): at the chosen threshold about 2.2 false alarms per true buyer. Whether this is useful depends on intervention costs, which were not specified.
3. **RF vs CatBoost is a practical tie**, decided on cost/stability. A different priority (precision, threshold stability) would select CatBoost; no evidence here says that choice would be worse.
4. Unequal search budgets (RF 12/18, CatBoost 12/27 sampled; LR 11/11, DT 12/12 exhaustive); the inner-CV landscape was flat (final RF candidates 0.363–0.375 inner AP), so the specific hyper-parameters are not meaningful.
5. Class-weighted probabilities are not calibrated; if probabilities are shown on a dashboard they need calibration (not done).
6. Threshold selected on 2/3-size inner models and applied to a full-size model; the final threshold (0.45) is lower than the fold thresholds (mean 0.53), which shifts precision/recall; ranking metrics (AP, ROC-AUC) are unaffected.
7. Stage 3 EDA used labels of all rows including test rows, so the test set is nearly, not strictly, label-blind. The model comparison used the same outer folds to compare 4 models × 3 scenarios, so the validation numbers are mildly optimistic; the test set is the unbiased check, and it agreed with validation.
8. Random Forest + class weights + in-fold selection was frozen once; the test bootstrap interval reflects test-sample noise only (n = 2,441, 382 buyers).
9. One data set from one site over about 10 months; no time-based split; generalisation to other periods or shops is unknown. Same-user sessions across folds cannot be excluded (no user ID; UCI states each session is a different user).

### 7.10 Files (Stage 7)
Created in `data/stage7/`: `selection_rule.md`, `final_config.json`, `test_results.json`, `test_predictions.csv`, `test_curves_and_confusion.png`, `comparison_{E2,R,E4}.csv`, `paired_comparison_{E2,R,E4}.csv`, `confusion_matrix_pooled_{E2,R,E4}.csv`, `confusion_matrix_per_fold_{E2,R,E4}.csv`, `confusion_validation_{E2,R,E4}.png`, `curves_validation_{E2,R,E4}.png`, `pooled_oof_{E2,R,E4}.json`, `validation/{fold_metrics,oof_predictions}_{E2,R,E4}.csv`, `e4/` (per-model fold metrics, candidate results, selection logs, run_config.json), `e4_log.txt`.
Created elsewhere: `data/final_model_selection.json` (selection record), `data/test_set_access_log.txt` (single access: `RandomForest`).
Code created: `src/stage7_e4_run.py`, `src/stage7_compare.py`, `src/stage7_tables.py`, `src/stage7_final.py`.
Modified: this report only (Stage 6 end-note earlier; Stage 7 sections appended). Not modified: Stage 1–6 outputs, `data/stage6/`, `data/stage6_audit/`, `data/search_candidates.json`, `src/step5_models.py`, `src/feature_pool.py`, `src/nested_cv.py`.

**Stage 7 is complete. Final model: Random Forest (scenario E2, without PageValues). Stage 8 / dashboard not started.**

---

## Stages 8–10 — Dashboard, Results/Visualisation, Final Presentation

Date: 2026-12-13. No Stage 1–7 result was changed; no hyper-parameter was tuned; the test set was **not** opened again (`data/test_set_access_log.txt` still reads `RandomForest`, single access from Stage 7).

### 8.1 Audit of Stage 1–7 artifacts (verified, not assumed)
- `data/final_model_selection.json` → model RandomForest, selected_from validation, scenario E2; frozen configuration in `data/stage7/final_config.json` (500 trees, max_depth None, min_samples_leaf 5, threshold 0.45, 21 selected features).
- `data/stage7/test_results.json` and `test_predictions.csv` re-checked: the confusion matrix recomputed from the predictions is TN 1,488 / FP 571 / FN 125 / TP 257; AP 0.373, ROC-AUC 0.786, F1 0.425, precision 0.310, recall 0.673 — equal to the values quoted in the brief and in Stage 7.
- Validation tables (`comparison_{E2,R,E4}.csv`, confusion matrices, paired comparisons) exist and were reused unchanged by the dashboard and slides.
- Saved figures reused: `figures/01–06`, `data/stage7/*.png`. Test PR/ROC curves are redrawn from the saved test predictions (no re-scoring).

### 8.2 Model persistence — defect and fix
- *Cause:* the in-fold pipeline's `ColumnTransformer` used three lambda column selectors (`_cols(lambda c: …)` in `src/step5_models.py`), which cannot be pickled (Stage 7's attempt to save the fitted model failed for this reason).
- *Fix:* a picklable class `ColumnKind("num"|"bin"|"nom")` with exactly the same logic replaces the lambdas (`step5_models._infold_preprocessor`). This is the only change to an earlier-stage code file; it changes no behaviour.
- *Evidence that behaviour is unchanged:* re-running the Stage 6/7 validation refit for Random Forest in scenario E2 with the modified code reproduces the saved Average Precision of all 5 outer folds exactly (max |ΔAP| = 0.0).
- *Rebuild:* `src/build_final_model.py` reads the frozen configuration, fits the pipeline on the 9,764 training rows only (no tuning, no test access), asserts that the 21 selected features equal the frozen list and that hyper-parameters equal (500, None, 5), checks that a second fit gives identical predictions, saves `models/final_random_forest.joblib` (13 MB), reloads it and confirms identical predictions, and writes `models/final_model_meta.json` and `models/final_model_feature_importance.csv`.
- *Limit of the verification:* Stage 7 did not save the model it used on the test set, and re-scoring the test set to compare would be a second test evaluation, which I did not do. Equivalence to the Stage 7 model therefore rests on determinism (fixed seeds), identical configuration and identical selected features, not on a bit-wise comparison of test predictions.

### 8.3 Dashboard (Stage 8) and visualisations (Stage 9)
`src/dashboard.py` — Tkinter with embedded matplotlib (no new dependency; Pillow is a matplotlib dependency). Eight tabs (Overview, Data & EDA, Features, Model comparison (CV), E2/R/E4, Final test result, Predict, Limitations). All numbers are read from saved files; each chart has a title, labelled axes and a short explanation; CV results and final test results are separated and labelled. The prediction tab loads the frozen model, validates inputs (numbers, ranges, whole numbers, duration without pages, unknown categories) and reports a model **score** (explicitly not a calibrated probability) and the decision at the frozen threshold 0.45, with test-set context (precision 0.31, recall 0.67) and the limits (completed sessions only, no live validation, PageValues not an input). PageValues is set to 0 internally and ignored by the pipeline (the E2 pool drops it before selection).
Corrections made while testing the dashboard (visual QA with screenshots): DPI awareness and window sizing; explanatory text placed so that it is not cut off; EDA captions corrected to describe the saved figures accurately (04 = correlation matrix, 05 = box-plots of PageValues/ProductRelated_Duration/ExitRates); a note is shown when the inputs came from a training example.

### 8.4 Presentation materials (Stage 10)
`src/make_presentation.py` builds `presentation/Final_Presentation.pptx` (17 slides with speaker notes; charts drawn from the saved CSV/JSON; dashboard screenshots from the self-test), installed `python-pptx` (needed only for building the slides). Also: `presentation/Speaking_Guide.md`, `presentation/Instructor_QA.md` (28 questions), `reports/Random_Forest_Explained.md`, `reports/Dashboard_Demo_Guide.md`, `reports/Final_Project_Report.md` (all ten instructor requirements). Slides were exported through PowerPoint and inspected for overflow.

### 8.5 Tests performed
| Test | Result |
|---|---|
| Model rebuild assertions (features, hyper-parameters, determinism, reload) | pass |
| RF E2 validation reproduction after the `ColumnKind` change | exact (ΔAP = 0) |
| Dashboard self-test (`--selftest`): 8 tabs render, 3 comparison scenarios, 6 EDA figures, default/example predictions, 7 invalid or out-of-range inputs, displayed test metrics and confusion matrix equal Stage 7 values | 28 pass, 0 fail |
| Test-set log unchanged | `RandomForest` (single access) |
| PowerPoint export of all 17 slides, visual check | no overflow; layout acceptable |

### 8.6 Remaining limitations (unchanged, all displayed in the dashboard)
PageValues / ExitRates / BounceRates availability unresolved; completed-session data only; uncalibrated scores; Random Forest ≈ CatBoost; unequal search budgets; Stage 3 EDA label exposure of all rows including test rows; one shop, about 10 months. Not done: real-time validation, probability calibration, cost-based threshold, time-based validation.

### 8.7 Dashboard rebuilt with Flask (requested after the first delivery)
You asked for a Flask dashboard with a more attractive UI that also explains what the teacher required. Delivered as `src/dashboard_flask.py` (+ `src/web_charts.py`, `src/web/templates/index.html`, `src/web/static/style.css`, `src/web/static/app.js`); Flask 3.1.3 was installed (the only new dependency; the presentation builder also needs `python-pptx`). The earlier Tkinter dashboard `src/dashboard.py` is kept unchanged as an alternative.
- Ten sections: Overview, **Teacher requirements** (each of the ten instructor requirements with the original wording, what was done and where to see it), Data & EDA, Features, The model (Random Forest mechanics and formulas), Model comparison (E2/R/E4 buttons), E2·R·E4, Final test result, Predict, Limitations.
- Design: sidebar navigation, KPI cards, one blue accent on a light background, badges that separate CROSS-VALIDATION from FINAL TEST and PRIMARY/SECONDARY/SUPPLEMENTARY scenarios. The instructor asked for a *simple* design without unnecessary colours; the page therefore uses a single accent colour, no animation beyond a short fade, and no external libraries or internet access (charts are PNGs drawn with matplotlib from saved outputs, started once at launch).
- Same scientific content as before: all numbers come from saved files; the prediction page loads the frozen model, validates input on the server (numbers, ranges, whole numbers, duration without pages, unknown categories, NaN, non-JSON requests), shows a score (not a probability) with the 0.45 decision and the test-set context; the example buttons read only training rows.
- Tests: `python src/dashboard_flask.py --selftest` → 52 PASS, 0 FAIL (all sections present, displayed test metrics and confusion cells equal the Stage 7 values, all charts and EDA figures served, a figure route that rejects other files, valid and 8 kinds of invalid predictions, out-of-range warning, test-access log unchanged = `RandomForest`). Visual check with headless Edge screenshots of every section (`presentation/screenshots_web/`); two issues found and fixed (a chart legend overlapping bars; long unrounded numbers in the example form). Slide 14 of the presentation now shows the Flask dashboard.
- Launch: `.venv\Scripts\python.exe src\dashboard_flask.py` (opens http://127.0.0.1:5000).
