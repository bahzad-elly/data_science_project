"""
Stage 5 - Model definitions and preprocessing pipelines (NO training / evaluation here).

Stage 6 imports ONLY:  load_train_raw / load_baseline_train, build_infold_models, load_search_candidates, EXPERIMENTS,
                        outer_folds, inner_cv, assert_train_only   (see nested_cv.py)
TEST-SET PROTECTION (structural, not just a log): no public function returns test features or labels except
get_final_test_data(), which additionally requires data/final_model_selection.json (written by Stage 7 from validation evidence)
and refuses a second call. Stage-6 code receives training rows only and calls assert_train_only() on every frame it uses.
All four models use the SAME rows, the SAME train/test split, the SAME feature information
and the SAME CV scheme, so that Stage 6/7 comparisons are fair.
"""
import itertools, json, hashlib, zlib
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
import feature_pool as fp
from feature_pool import PoolBuilder, InFoldSelector, is_binary

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
TARGET = "Revenue"

# ---- Feature roles (from Stage 4 output: data/selected_features.csv) ----
BINARY = ["HasPageValue", "IsNov", "Season_Autumn", "Season_Spring"]      # already 0/1 -> never scaled
# Nominal categories: identifiers / labels, NOT measurements. Taken as raw strings from shoppers_clean.csv.
NOMINAL = ["VisitorType", "Month", "TrafficType", "Region", "Browser", "OperatingSystems"]

# Features derived from PageValues (Stage 4). Removed together in the "without PageValues" experiment.
PAGEVALUE_FAMILY = ["PageValues", "log_PageValues", "HasPageValue"]

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def _load_all_baseline(include_nominal=True, use_pagevalues=True):
    """PRIVATE. Stage-4 fixed-feature baseline frame for ALL rows (train + test). Do not call from Stage 6."""
    feats = pd.read_csv(ROOT / "data/shoppers_features.csv")
    clean = pd.read_csv(ROOT / "data/shoppers_clean.csv")
    selected = pd.read_csv(ROOT / "data/selected_features.csv")["feature"].tolist()
    assert len(feats) == len(clean) and (feats[TARGET].values == clean[TARGET].values).all(), "row alignment broken"
    X = feats[selected].copy()
    if not use_pagevalues:
        X = X.drop(columns=[c for c in PAGEVALUE_FAMILY if c in X.columns])
    if include_nominal:
        for c in NOMINAL:                      # nominal codes become STRINGS -> can never be treated as numbers
            X[c] = clean[c].astype(str).values
    return X, feats[TARGET].astype(int)


def numeric_columns(X):
    return [c for c in X.columns if c not in NOMINAL and c not in BINARY]


def _split_positions(y):
    """PRIVATE. Row positions (not data) of the stratified 80/20 split, identical to Stage 4's
    train_test_split(..., test_size=0.2, stratify=y, random_state=42). Stratification needs all labels; nothing else does."""
    return train_test_split(np.arange(len(y)), test_size=0.2, stratify=np.asarray(y), random_state=SEED)


def _load_all_raw():
    """PRIVATE. Cleaned data (Stage 3 output) for ALL rows, WITHOUT target engineering/selection. Contains test rows."""
    clean = pd.read_csv(ROOT / "data/shoppers_clean.csv")
    X = clean.drop(columns=[TARGET]).copy()
    for c in ("VisitorType", "Month", "TrafficType", "Region", "Browser", "OperatingSystems"):
        X[c] = X[c].astype(str)
    return X, clean[TARGET].astype(int)


def load_train_raw():
    """PUBLIC entry point for Stage 6/7 selection work (primary, in-fold pipelines): TRAINING rows only."""
    X, y = _load_all_raw()
    tr, _ = _split_positions(y)
    return X.iloc[tr], y.iloc[tr]


def load_baseline_train(include_nominal=True, use_pagevalues=True):
    """PUBLIC: training rows only of the fixed-Stage-4 baseline."""
    X, y = _load_all_baseline(include_nominal, use_pagevalues)
    tr, _ = _split_positions(y)
    return X.iloc[tr], y.iloc[tr]


def assert_train_only(X):
    """Runtime guard used by every Stage-6 entry point: X must contain training rows only. Uses row INDICES from
    data/split_indices.csv (no features, no labels)."""
    saved = pd.read_csv(ROOT / "data/split_indices.csv")
    test_idx = set(saved.loc[saved.split == "test", "row_index"])
    train_idx = set(saved.loc[saved.split == "train", "row_index"])
    idx = set(X.index)
    assert not idx & test_idx, "TEST ROWS PRESENT - refusing to continue"
    assert idx <= train_idx, "rows outside the training portion"
    return True


def get_final_test_data(final_model_name):
    """The ONLY function returning test features/labels. Gates: (1) data/final_model_selection.json must exist and name the same
    model (written by Stage 7 after validation-based selection); (2) single use. Returns RAW cleaned test rows."""
    sel = ROOT / "data/final_model_selection.json"
    assert sel.exists(), "no Stage-7 selection record: the test set cannot be opened"
    rec = json.loads(sel.read_text())
    assert rec.get("model") == final_model_name and rec.get("selected_from") == "validation", "selection record mismatch"
    log = ROOT / "data/test_set_access_log.txt"
    assert not log.exists(), f"test set already opened: {log.read_text()!r}  (single-use by design)"
    log.write_text(final_model_name)
    X, y = _load_all_raw()
    _, te = _split_positions(y)
    return X.iloc[te], y.iloc[te]


def _ohe():
    # unseen / very rare categories are grouped (min_frequency) instead of exploding the feature count
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False)


def _preprocessor(X, scale):
    num = numeric_columns(X)
    nom = [c for c in NOMINAL if c in X.columns]
    steps = [("num", StandardScaler() if scale else "passthrough", num),
             ("bin", "passthrough", [c for c in BINARY if c in X.columns])]
    if nom:
        steps.append(("nom", _ohe(), nom))
    return ColumnTransformer(steps, verbose_feature_names_out=False)


def build_models(X, weighted=True):
    """Unfitted models. weighted=True/False applies cost-sensitive class weights to ALL four models alike
    (experiment E1). Never resampling."""
    cw = "balanced" if weighted else None
    cb_cw = "Balanced" if weighted else None
    models = {
        "LogisticRegression": Pipeline([
            ("prep", _preprocessor(X, scale=True)),
            ("clf", LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000,
                                       class_weight=cw, random_state=SEED))]),
        "DecisionTree": Pipeline([
            ("prep", _preprocessor(X, scale=False)),
            ("clf", DecisionTreeClassifier(criterion="gini", max_depth=6, min_samples_leaf=20,
                                           class_weight=cw, random_state=SEED))]),
        "RandomForest": Pipeline([
            ("prep", _preprocessor(X, scale=False)),
            ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt",
                                           class_weight=cw, n_jobs=-1, random_state=SEED))]),
    }
    nom = [c for c in NOMINAL if c in X.columns]
    try:
        from catboost import CatBoostClassifier
        models["CatBoost"] = CatBoostClassifier(          # native categorical handling: pass cat_features at fit()
            iterations=500, learning_rate=0.05, depth=6, l2_leaf_reg=3, loss_function="Logloss",
            eval_metric="AUC", auto_class_weights=cb_cw, cat_features=nom,
            random_seed=SEED, verbose=0, allow_writing_files=False)
    except ImportError:
        print("catboost not installed")
    return models


# Search spaces prepared for Stage 6 (NOT executed in Stage 5). Same CV for all.
PARAM_GRIDS = {
    "LogisticRegression": {"clf__C": [0.01, 0.1, 1, 10]},
    "DecisionTree": {"clf__max_depth": [3, 5, 7, 10], "clf__min_samples_leaf": [5, 20, 50]},
    "RandomForest": {"clf__n_estimators": [300, 500], "clf__max_depth": [None, 10, 20],
                     "clf__min_samples_leaf": [1, 3, 5]},
    "CatBoost": {"depth": [4, 6, 8], "learning_rate": [0.03, 0.05, 0.1], "l2_leaf_reg": [1, 3, 10]},
}
# ---- Metrics: two distinct families (never mixed in one ranking) ----
# Probability-based: use predicted probabilities / scores, independent of any threshold.
#   Hyper-parameter tuning and primary model comparison use THESE (primary = average_precision, secondary = roc_auc).
PROB_METRICS = ["average_precision", "roc_auc"]
# Threshold-based: need a hard decision "p >= t". Reported only AFTER a threshold has been fixed (see THRESHOLD_POLICY).
THRESHOLD_METRICS = ["precision", "recall", "f1", "balanced_accuracy"]

THRESHOLD_POLICY = {
    "data": "training portion only: out-of-fold predicted probabilities from CV (CV defined above)",
    "criterion": "threshold maximising F1 on the pooled OOF probabilities (same rule for every model/experiment)",
    "grid": "np.linspace(0.01, 0.99, 99)",
    "when": "after hyper-parameters are fixed; threshold is part of the fitted model and is frozen before any test-set use",
    "unbiased_validation": "for the Stage-7 comparison table, choose the threshold INSIDE each outer fold (nested: inner-CV OOF "
                           "on the outer-training part) and score on the outer-validation part; the plain pooled-OOF threshold "
                           "is reported only for the final model's operating point",
    "test_set": "never used to choose or adjust the threshold",
}

# ---- Controlled experiments (prepared, NOT run) ----
# R is the single reference configuration. Each experiment changes EXACTLY ONE factor of R.
# (R is shared by E1/E2/E3 - it is tuned once, so there are 4 distinct configurations x 4 models = 16 tuned model-configs.)
REFERENCE = dict(include_nominal=True,   # feature view B (Stage-4 20 features + 6 raw nominal columns)
                 use_pagevalues=True,    # PageValues family kept
                 weighted=True)          # cost-sensitive class weights
EXPERIMENTS = {
    "R":                     REFERENCE,
    "E1_unweighted":         dict(REFERENCE, weighted=False),        # E1: class weights   (R = weighted)
    "E2_without_pagevalues": dict(REFERENCE, use_pagevalues=False),  # E2: PageValues       (R = with)
    "E3_view_A":             dict(REFERENCE, include_nominal=False), # E3: feature view     (R = view B)
}
EXPERIMENT_FACTOR = {"E1_unweighted": "weighted", "E2_without_pagevalues": "use_pagevalues", "E3_view_A": "include_nominal"}


def check_one_factor_design():
    """Assert that every experiment differs from R in exactly the one declared factor."""
    for name, cfg in EXPERIMENTS.items():
        diff = [k for k in REFERENCE if cfg[k] != REFERENCE[k]]
        expected = [] if name == "R" else [EXPERIMENT_FACTOR[name]]
        assert diff == expected, f"{name}: differs in {diff}, expected {expected}"
    return True


# ---- Cross-validation design (nested; all on the TRAINING portion only) ----
# Outer loop: model assessment.  Inner loop: tuning + threshold.  Identical for every model and experiment.
TUNING = dict(scoring="average_precision",       # primary probability-based metric (see PROB_METRICS)
              inner_splits=3,                    # inner StratifiedKFold(3, shuffle, seed = SEED + outer_fold_index)
              max_candidates=12)                 # same search budget for every model (full grid if it is smaller;
                                                 # otherwise 12 candidates sampled with random_state=SEED)
NESTED_PROCEDURE = [
    "for each outer fold k in OUTER (5-fold stratified, seed 42) on the training portion:",
    "  T_k = outer-training rows, V_k = outer-validation rows (V_k labels are NOT read by any step below until step 5)",
    "  Every candidate pipeline is  PoolBuilder -> InFoldSelector -> preprocessing -> classifier, so pool statistics and the",
    "  feature selection are re-fitted on whatever training subset the pipeline is fitted on (inner-train or T_k).",
    "  1. inner tuning: on T_k only, inner 3-fold CV over the candidate list (candidate_list); pool + selection + model are fitted",
    "     on each inner-training part only; best candidate = highest mean inner Average Precision",
    "  2. inner threshold: with the best candidate, pooled inner out-of-fold probabilities on T_k; t_k = argmax F1 over the grid",
    "  3. refit: pool + feature selection + preprocessing + classifier fitted on ALL of T_k (V_k labels never seen)",
    "  4. freeze: selected features, model, hyper-parameters and t_k are now fixed",
    "  5. assess: V_k features pass through the frozen pipeline (selected columns of T_k) -> probabilities once ->",
    "     probability metrics; apply frozen t_k -> threshold metrics",
    "report mean +/- sd over the 5 outer folds; V_k results never feed back into tuning, selection or thresholds",
    "FINAL model (after Stage-7 selection): plain CV on the whole training portion for hyper-parameters + OOF threshold, "
    "refit (incl. feature selection) on the whole training portion, then ONE test-set evaluation. The nested numbers estimate "
    "the performance of the PROCEDURE, not of that one refitted model.",
]

# PRIMARY evaluation = in-fold selection; Stage-4 fixed features = documented baseline.
FEATURE_SELECTION_MODE = "in_fold"        # primary.  "fixed_stage4" = baseline built by load_data()/build_models()
CV_ESTIMATE_LABEL = {
    "in_fold": "feature selection nested in every training subset; still not fully unbiased: Stage-3 EDA looked at the whole "
               "cleaned data set (labels included) and same-user duplicate sessions cannot be identified",
    "fixed_stage4": "optimistically biased (magnitude unquantified): Stage-4 selection used the labels of all training rows, "
                    "including every outer-validation fold",
}


def outer_folds(Xtr, ytr):
    """Outer folds as POSITIONAL index arrays into the training portion. Same for every model and experiment."""
    return list(CV.split(Xtr, ytr))


def inner_cv(outer_index):
    return StratifiedKFold(n_splits=TUNING["inner_splits"], shuffle=True, random_state=SEED + outer_index)


def verify_cv_design(save=True):
    """Structural checks only: partitions, disjointness, stratification, identical folds across experiments, no test rows.
    Uses training rows only; the test portion is represented by indices from split_indices.csv."""
    Xtr0, ytr0 = load_baseline_train(REFERENCE["include_nominal"], REFERENCE["use_pagevalues"])
    assert_train_only(Xtr0)
    base = outer_folds(Xtr0, ytr0)
    val_all = np.concatenate([v for _, v in base])
    assert sorted(val_all) == list(range(len(Xtr0))), "outer validation folds must partition the training portion"
    for tr, va in base:
        assert not set(tr) & set(va)
    for name, cfg in EXPERIMENTS.items():              # same folds under every experiment (only columns change)
        Xtr, ytr = load_baseline_train(cfg["include_nominal"], cfg["use_pagevalues"])
        assert (Xtr.index == Xtr0.index).all() and (ytr.values == ytr0.values).all()
        for (a, b), (c, d) in zip(base, outer_folds(Xtr, ytr)):
            assert (a == c).all() and (b == d).all()
    for k, (tr, va) in enumerate(base):                # inner folds live strictly inside T_k
        for itr, iva in inner_cv(k).split(Xtr0.iloc[tr], ytr0.iloc[tr]):
            assert set(tr[itr]) | set(tr[iva]) == set(tr) and not set(tr[iva]) & set(va)
    if save:
        fold = np.empty(len(Xtr0), int)
        for k, (_, va) in enumerate(base):
            fold[va] = k
        pd.DataFrame({"row_index": Xtr0.index, "outer_fold": fold}).to_csv(ROOT / "data/cv_folds.csv", index=False)
    return [(len(tr), len(va)) for tr, va in base]


# ================= PRIMARY: in-fold selection pipelines (raw data in, everything fitted inside) =================
def _cols(pred):
    return lambda X: [c for c in X.columns if pred(c)]


class ColumnKind:
    """Picklable column selector for the in-fold ColumnTransformer (Stage 8 fix: it replaces the three lambdas that made the
    fitted pipeline impossible to serialise). Behaviour is identical to the former lambdas: kind 'num' = not nominal and not
    binary, 'bin' = not nominal and binary, 'nom' = nominal."""
    def __init__(self, kind):
        self.kind = kind

    def __call__(self, X):
        if self.kind == "num":
            return [c for c in X.columns if c not in NOMINAL and not is_binary(c)]
        if self.kind == "bin":
            return [c for c in X.columns if c not in NOMINAL and is_binary(c)]
        return [c for c in X.columns if c in NOMINAL]


def _infold_preprocessor(scale):
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", ColumnKind("num")),
        ("bin", "passthrough", ColumnKind("bin")),
        ("nom", _ohe(), ColumnKind("nom")),
    ], verbose_feature_names_out=False)


def build_infold_models(include_nominal=True, use_pagevalues=True, weighted=True, mi_fn=None, rf_fn=None):
    """Unfitted PRIMARY pipelines. Same pool, same selector, same class-weight flag for all four models."""
    cw, cb_cw = ("balanced", "Balanced") if weighted else (None, None)
    head = lambda: [("pool", PoolBuilder(include_nominal, use_pagevalues)),
                    ("select", InFoldSelector(mi_fn=mi_fn, rf_fn=rf_fn))]
    models = {
        "LogisticRegression": Pipeline(head() + [("prep", _infold_preprocessor(True)),
            ("clf", LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, class_weight=cw, random_state=SEED))]),
        "DecisionTree": Pipeline(head() + [("prep", _infold_preprocessor(False)),
            ("clf", DecisionTreeClassifier(criterion="gini", max_depth=6, min_samples_leaf=20, class_weight=cw, random_state=SEED))]),
        "RandomForest": Pipeline(head() + [("prep", _infold_preprocessor(False)),
            ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt", class_weight=cw,
                                           n_jobs=-1, random_state=SEED))]),
    }
    from catboost import CatBoostClassifier
    models["CatBoost"] = Pipeline(head() + [("clf", CatBoostClassifier(
        iterations=500, learning_rate=0.05, depth=6, l2_leaf_reg=3, loss_function="Logloss", eval_metric="AUC",
        auto_class_weights=cb_cw, cat_features=list(NOMINAL) if include_nominal else [],
        random_seed=SEED, verbose=0, allow_writing_files=False))])
    return models


# ---- Search budget: deterministic candidate lists ----
def candidate_list(name, max_candidates=None, seed=SEED):
    """Hyper-parameter candidates for one model, as dicts keyed for the pipeline ('clf__...').
    exhaustive : the whole grid, in itertools.product order, if it has <= max_candidates points.
    sampled    : otherwise max_candidates points drawn WITHOUT replacement with np.random.RandomState(seed), kept in grid order.
    Same call -> same list, in every run, for every outer/inner fold (the list is fixed once, not re-drawn per fold)."""
    max_candidates = max_candidates or TUNING["max_candidates"]
    grid = {(k if k.startswith("clf__") else "clf__" + k): v for k, v in PARAM_GRIDS[name].items()}
    keys = list(grid)
    combos = [dict(zip(keys, v)) for v in itertools.product(*grid.values())]
    n = len(combos)
    if n <= max_candidates:
        return combos, "exhaustive", n
    idx = sorted(np.random.RandomState(seed).choice(n, max_candidates, replace=False).tolist())
    return [combos[i] for i in idx], "sampled", n


def search_summary():
    out = {}
    for name in PARAM_GRIDS:
        cands, mode, n = candidate_list(name)
        out[name] = dict(grid_size=n, evaluated=len(cands), mode=mode, coverage=round(len(cands) / n, 3),
                         fits_per_experiment=len(cands) * TUNING["inner_splits"] * CV.get_n_splits())
    return out


# ---- Fold plan (identical for every model/experiment by construction; hashed to prove it) ----
def fold_plan(Xtr, ytr):
    plan = {}
    for k, (tr, va) in enumerate(outer_folds(Xtr, ytr)):
        plan[f"outer{k}"] = (tr.tolist(), va.tolist())
        for j, (itr, iva) in enumerate(inner_cv(k).split(Xtr.iloc[tr], ytr.iloc[tr])):
            plan[f"outer{k}_inner{j}"] = (itr.tolist(), iva.tolist())
    return plan


def plan_hash(plan):
    return hashlib.sha1(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:12]


SPY_CALLS = []     # shared registry: sklearn.clone deep-copies scorer objects, so per-instance records would be lost


class _SpyScorer:
    """Stand-in for MI / RF-importance: records which rows/labels it is handed, returns deterministic pseudo-scores.
    Used ONLY by structural checks so that no classifier is fitted."""
    def __init__(self, tag):
        self.tag, self.calls = tag, []

    def __call__(self, Xf, y):
        rec = dict(tag=self.tag, index=set(Xf.index), cols=list(Xf.columns), y_has_nan=bool(pd.isna(y).any()),
                   y_aligned=set(getattr(y, "index", [])) == set(Xf.index))
        self.calls.append(rec); SPY_CALLS.append(rec)
        rs = np.random.RandomState(zlib.crc32(self.tag.encode()))
        return pd.Series(rs.rand(Xf.shape[1]) * (0.02 if self.tag == "rf" else 0.2), index=Xf.columns)


def verify_infold_design():
    """Structural validation of the in-fold design. NO classifier is fitted, no metric is computed, test labels are masked."""
    res = {}
    X, y_all = _load_all_raw()                    # features of all rows (label-free uses only); labels masked right below
    tr_pos, te_pos = _split_positions(y_all)
    Xtr, ytr = X.iloc[tr_pos], y_all.iloc[tr_pos]
    # --- test rows: identical to the saved split (indices only), and their labels are destroyed from here on
    saved = pd.read_csv(ROOT / "data/split_indices.csv")
    assert set(saved[saved.split == "train"].row_index) == set(Xtr.index)
    assert set(saved[saved.split == "test"].row_index) == set(X.index[te_pos])
    test_idx = set(X.index[te_pos])
    y_masked = y_all.astype(float).copy(); y_masked.iloc[te_pos] = np.nan             # test labels poisoned
    del y_all
    assert not set(Xtr.index) & test_idx and assert_train_only(Xtr)
    folds = outer_folds(Xtr, ytr)

    def run_selector(rows, outer_val_rows, inner_val_rows, include_nominal=True, use_pagevalues=True):
        """Fit pool+selector on `rows` only, with all labels outside `rows` poisoned, via spies."""
        forbidden = set(outer_val_rows) | set(inner_val_rows) | test_idx
        yy = y_masked.copy(); yy.loc[list(forbidden)] = np.nan                        # poison every non-training label
        pb = PoolBuilder(include_nominal, use_pagevalues).fit(X.loc[rows])
        pool = pb.transform(X.loc[rows])
        mi, rf = _SpyScorer("mi"), _SpyScorer("rf")
        sel = InFoldSelector(mi_fn=mi, rf_fn=rf).fit(pool, yy.loc[rows])              # raises if a NaN label arrives
        for spy in (mi, rf):
            for c in spy.calls:
                assert not c["y_has_nan"] and c["index"] == set(rows) and not (c["index"] & forbidden)
        assert set(pb.fit_index_) == set(rows) and set(sel.fit_index_) == set(rows)
        return pb, pool, sel, mi, rf

    n_sel = 0
    for k, (tr, va) in enumerate(folds):
        T_rows, V_rows = Xtr.index[tr], Xtr.index[va]
        # (a) outer-fold selection
        pb, pool, sel, _, _ = run_selector(T_rows, V_rows, [])
        # top-5 traffic levels learned from T_k only
        expect = [k_ for k_, _ in sorted(X.loc[T_rows, "TrafficType"].astype(str).value_counts().items(), key=lambda kv: (-kv[1], kv[0]))[:5]]
        assert pb.top_traffic_ == expect
        # E2: PageValues family absent from the candidate pool BEFORE selection, and from the selector's input
        pb2, pool2, sel2, mi2, rf2 = run_selector(T_rows, V_rows, [], use_pagevalues=False)
        assert not any("PageValue" in c for c in pool2.columns), "E2 pool still contains PageValues family"
        assert all(not any("PageValue" in c for c in call["cols"]) for call in mi2.calls + rf2.calls)
        assert not any("PageValue" in c for c in sel2.selected_)
        assert all(c in pool.columns for c in fp.PAGEVALUE_FAMILY)                    # ...and R does contain them
        # (b) inner-fold selections (selection is re-fitted inside every inner-training part)
        for j, (itr, iva) in enumerate(inner_cv(k).split(Xtr.iloc[tr], ytr.iloc[tr])):
            run_selector(T_rows[itr], V_rows, T_rows[iva]); n_sel += 1
        n_sel += 1
    res["selections_checked"] = n_sel
    # --- guard is live: a held-out (NaN) label reaching the selector must raise
    try:
        pb = PoolBuilder().fit(X.loc[Xtr.index[folds[0][0]]]); pool = pb.transform(X.loc[Xtr.index[folds[0][0]]])
        bad = y_masked.loc[pool.index].copy(); bad.iloc[0] = np.nan
        InFoldSelector(mi_fn=_SpyScorer("mi"), rf_fn=_SpyScorer("rf")).fit(pool, bad)
        raise RuntimeError("guard did not fire")
    except AssertionError:
        res["nan_label_guard"] = "fires"
    # --- cache is content-addressed (same rows+labels -> reused, different rows -> recomputed)
    before = dict(fp.SELECTION_STATS)
    mi, rf = _SpyScorer("mi"), _SpyScorer("rf")
    T0 = Xtr.index[folds[0][0]]; pool = PoolBuilder().fit(X.loc[T0]).transform(X.loc[T0])
    InFoldSelector(mi_fn=mi, rf_fn=rf).fit(pool, y_masked.loc[T0]); InFoldSelector(mi_fn=mi, rf_fn=rf).fit(pool, y_masked.loc[T0])
    InFoldSelector(mi_fn=mi, rf_fn=rf).fit(pool.iloc[:-5], y_masked.loc[T0].iloc[:-5])
    assert fp.SELECTION_STATS["computed"] - before["computed"] == 2 and fp.SELECTION_STATS["cache_hits"] - before["cache_hits"] == 1
    res["cache"] = "content-addressed"

    # --- pipelines build for every experiment; preprocessing part fits on T_k only (selection with spies, no classifier fitted)
    hashes = {}
    for name, cfg in EXPERIMENTS.items():
        ms = build_infold_models(cfg["include_nominal"], cfg["use_pagevalues"], cfg["weighted"], _SpyScorer("mi"), _SpyScorer("rf"))
        Xe_tr, ytr_e = Xtr, ytr
        plan_h = plan_hash(fold_plan(Xe_tr, ytr_e))
        for mname, pipe in ms.items():
            hashes[(name, mname)] = plan_h                       # folds come from (row ids, y, seed) only
        T = Xtr.index[folds[0][0]]
        for mname in ("LogisticRegression", "DecisionTree", "RandomForest"):
            Z = Pipeline(ms[mname].steps[:-1]).fit_transform(X.loc[T], y_masked.loc[T])
            assert Z.shape[0] == len(T) and np.isfinite(Z).all()
        if not cfg["use_pagevalues"]:
            assert not any("PageValue" in c for c in Pipeline(ms["RandomForest"].steps[:2]).fit(X.loc[T], y_masked.loc[T]).transform(X.loc[T]).columns)
        assert [type(s[1]).__name__ for s in ms["CatBoost"].steps][:2] == ["PoolBuilder", "InFoldSelector"]
    assert len(set(hashes.values())) == 1, "fold assignments differ between models/experiments"
    res["fold_plan_hash"] = next(iter(hashes.values())); res["fold_plan_checked_for"] = len(hashes)

    # --- Stage-4 equivalence (label-free / table-driven; nothing is fitted)
    pb_full = PoolBuilder().fit(X); pool_full = pb_full.transform(X)
    s4 = pd.read_csv(ROOT / "data/shoppers_features.csv"); sel4 = pd.read_csv(ROOT / "data/selected_features.csv")["feature"].tolist()
    for c in sel4:
        assert np.allclose(pool_full[c].values, s4[c].values), f"pool differs from Stage 4 for {c}"
    rank4 = pd.read_csv(ROOT / "data/feature_ranking.csv", index_col=0)
    dropped = fp.corr_filter(pool_full.loc[Xtr.index, [c for c in pool_full.columns if c not in NOMINAL]])
    assert set(pool_full.columns) - set(NOMINAL) - set(dropped) == set(rank4.index), "corr filter != Stage 4"
    sel_rebuilt, _ = fp.combine_and_select(rank4["MI"], rank4["RF"])
    assert set(sel_rebuilt) == set(sel4), "selection rule does not reproduce Stage 4's SET of features"
    # Stage 4 saved order within tied scores depended on Python's per-process string hashing; ours is name-ordered (deterministic)
    for _ in range(3):
        assert fp.combine_and_select(rank4["MI"].sample(frac=1, random_state=_), rank4["RF"])[0] == sel_rebuilt
    res["stage4_equivalence"] = "pool, corr filter and selection rule reproduce Stage 4 (default MI/RF scorers NOT executed)"
    res["pool_size"] = (pool_full.shape[1] - len(NOMINAL))
    return res


# ---- Candidate file = single source of truth for the search ----
CANDIDATES_FILE = ROOT / "data/search_candidates.json"


def save_search_candidates():
    out = {"_meta": dict(seed=SEED, max_candidates=TUNING["max_candidates"], numpy=np.__version__,
                         sampler="np.random.RandomState(seed).choice(n, k, replace=False), sorted")}
    for name in PARAM_GRIDS:
        c, mode, n = candidate_list(name)
        out[name] = dict(mode=mode, grid_size=n, evaluated=len(c), candidates=c)
    CANDIDATES_FILE.write_text(json.dumps(out, indent=1))
    return out


def load_search_candidates():
    """What Stage 6 must use. Reads the saved file AND asserts it equals a fresh deterministic recomputation, so the file
    that is documented is exactly the list that is searched (and any drift - e.g. a library change - fails loudly)."""
    saved = json.loads(CANDIDATES_FILE.read_text())
    for name in PARAM_GRIDS:
        c, mode, n = candidate_list(name)
        assert saved[name]["candidates"] == c and saved[name]["mode"] == mode and saved[name]["grid_size"] == n, f"{name}: candidate drift"
    return {name: saved[name]["candidates"] for name in PARAM_GRIDS}


# ---- Pipeline-level fairness check: experiments differ from R in exactly the intended parameter(s) ----
def _flat_params(pipe):
    out = {}
    for k, v in pipe.get_params(deep=True).items():
        if callable(v) or hasattr(v, "get_params") or isinstance(v, (list, tuple)) and any(hasattr(i, "get_params") or isinstance(i, tuple) for i in v):
            continue                                   # sub-estimators / column selectors are compared via their own parameters
        out[k] = repr(v)
    out["_steps"] = repr([(n, type(e).__name__) for n, e in pipe.steps])
    return out


EXPECTED_DIFF = {   # experiment -> {model: set of differing parameter names}
    "E1_unweighted": {"LogisticRegression": {"clf__class_weight"}, "DecisionTree": {"clf__class_weight"},
                      "RandomForest": {"clf__class_weight"}, "CatBoost": {"clf__auto_class_weights"}},
    "E2_without_pagevalues": {m: {"pool__use_pagevalues"} for m in ("LogisticRegression", "DecisionTree", "RandomForest", "CatBoost")},
    "E3_view_A": {m: {"pool__include_nominal"} for m in ("LogisticRegression", "DecisionTree", "RandomForest")}
                 | {"CatBoost": {"pool__include_nominal", "clf__cat_features"}},   # cat_features follows include_nominal by construction
}


def check_pipeline_differences():
    ref = {m: _flat_params(p) for m, p in build_infold_models(**REFERENCE).items()}
    report = {}
    for name, cfg in EXPERIMENTS.items():
        if name == "R":
            continue
        other = {m: _flat_params(p) for m, p in build_infold_models(**cfg).items()}
        for m in ref:
            diff = {k for k in set(ref[m]) | set(other[m]) if ref[m].get(k) != other[m].get(k)}
            assert diff == EXPECTED_DIFF[name][m], f"{name}/{m}: differs in {diff}, expected {EXPECTED_DIFF[name][m]}"
            report[(name, m)] = sorted(diff)
    return report


# ---- Test-data access surface (static, AST-based) ----
TEST_ACCESS_SYMBOLS = {"_split_positions", "_load_all_raw", "_load_all_baseline", "get_final_test_data"}


def test_access_surface():
    """Which functions/modules can reach rows that include test data (static scan; a lint, not a security boundary)."""
    import ast
    found = {}
    for f in sorted((ROOT / "src").glob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
            names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
            hit = sorted((names & TEST_ACCESS_SYMBOLS) - {fn.name})
            if hit:
                found[f"{f.name}:{fn.name}"] = hit
    return found


if __name__ == "__main__":
    # Structural validation only: no classifier is fitted, no metric is computed, test rows are never loaded as data.
    for flag in (False, True):
        X, y = load_baseline_train(include_nominal=flag)
        assert_train_only(X)
        print(f"\n[baseline include_nominal={flag}] train X={X.shape}  pos-rate train={y.mean():.4f}")
        ms = build_models(X)
        print("models:", list(ms))
        for name in ("LogisticRegression", "DecisionTree", "RandomForest"):
            prep = ms[name].named_steps["prep"].fit(X)   # preprocessing fit only (no classifier)
            print(f"  {name:20s} preprocessed width = {prep.transform(X.head(5)).shape[1]}")
    check_one_factor_design()
    for name, cfg in EXPERIMENTS.items():
        Xe, ye = load_baseline_train(cfg["include_nominal"], cfg["use_pagevalues"])
        ms = build_models(Xe, cfg["weighted"])
        print(f"  {name:24s} cols={Xe.shape[1]:2d} PageValues_in_X={any(c in Xe for c in PAGEVALUE_FAMILY)} "
              f"RF.class_weight={ms['RandomForest'].named_steps['clf'].class_weight} "
              f"CatBoost.auto_class_weights={ms['CatBoost'].get_params().get('auto_class_weights')}")
    print("outer folds (n_train, n_val):", verify_cv_design())
    print("search budget:", json.dumps(search_summary()))
    save_search_candidates(); print("candidate file == recomputation:", bool(load_search_candidates()))
    print("pipeline diffs vs R:", check_pipeline_differences())
    print("test-data access surface:", test_access_surface())
    print("in-fold design:", verify_infold_design())
