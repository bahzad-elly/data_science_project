"""
Dry-run verification of the nested-CV runner (nested_cv.py) using SPY components only.
NO classifier is fitted (the 'classifier' is a recorder returning pseudo-probabilities from row ids, never from labels),
NO performance metric is computed (metrics are recorders), the test set is never loaded (training rows only).
"""
import ast, zlib, json, sys
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.pipeline import Pipeline
import nested_cv as ncv
import step5_models as m
import feature_pool as fp

EV = []
PARAM_NAMES = ("C", "max_depth", "min_samples_leaf", "n_estimators", "depth", "learning_rate", "l2_leaf_reg")


LAST = {}


class RowRecorder(BaseEstimator, TransformerMixin):
    """First pipeline step: pass-through that remembers which rows (and labels' index) are flowing, because later steps
    (ColumnTransformer) drop the index."""
    def fit(self, X, y=None):
        if y is not None:
            assert set(y.index) == set(X.index) and not pd.isna(y).any(), "labels missing / misaligned"
        return self

    def transform(self, X):
        LAST["rows"] = tuple(X.index); return X


class SpyClf(BaseEstimator, ClassifierMixin):
    def __init__(self, C=None, max_depth=None, min_samples_leaf=None, n_estimators=None, depth=None, learning_rate=None, l2_leaf_reg=None):
        self.C, self.max_depth, self.min_samples_leaf, self.n_estimators = C, max_depth, min_samples_leaf, n_estimators
        self.depth, self.learning_rate, self.l2_leaf_reg = depth, learning_rate, l2_leaf_reg

    def _params(self):
        return tuple(getattr(self, n) for n in PARAM_NAMES)

    def fit(self, X, y):
        assert len(y) == len(LAST["rows"]) == len(X) and not pd.isna(y).any()
        EV.append(("fit", frozenset(LAST["rows"]), self._params(), len(X)))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        rows = LAST["rows"]; assert len(rows) == len(X)
        shift = (zlib.crc32(repr(self._params()).encode()) % 1000) / 1e4                  # depends on parameters, never on labels
        base = np.array([((int(i) * 2654435761) % 1000) / 1000 for i in rows])
        p = np.clip(base * 0.5 + shift, 0, 1)
        EV.append(("predict", rows, self._params(), p.copy()))
        return np.c_[1 - p, p]


def spy_pipeline(real):
    return Pipeline([("rec", RowRecorder())] + real.steps[:-1] + [("clf", SpyClf())])


def spy_prob_metric(y, p):
    EV.append(("inner_metric", tuple(y.index))); return float(np.mean(p))


def spy_assess(y, p, thr):
    EV.append(("assess_metric", tuple(y.index), float(thr))); return dict(spy=0.0, threshold=float(thr))


_orig_choose = ncv.choose_threshold


def spy_choose(y_true, p, grid=ncv.THRESHOLD_GRID):
    EV.append(("threshold", np.asarray(y_true).copy(), np.asarray(p).copy())); return _orig_choose(y_true, p, grid)


def params_tuple(cand):
    d = {k.replace("clf__", ""): v for k, v in cand.items()}
    return tuple(d.get(n) for n in PARAM_NAMES)


def verify_model(name, cand_list, Xtr, ytr, cfg):
    EV.clear(); m.SPY_CALLS.clear()
    mi, rf = m._SpyScorer("mi"), m._SpyScorer("rf")
    real = m.build_infold_models(cfg["include_nominal"], cfg["use_pagevalues"], cfg["weighted"], mi, rf)[name]
    make = lambda: spy_pipeline(real)
    ncv.choose_threshold = spy_choose
    try:
        res, sel_log, _cand = ncv.run_nested(make, Xtr, ytr, cand_list, tag=name, prob_metric=spy_prob_metric, assess_metrics=spy_assess)
    finally:
        ncv.choose_threshold = _orig_choose
    folds = m.outer_folds(Xtr, ytr)
    expected_sets, seg_start = {}, 0
    ends = [i for i, e in enumerate(EV) if e[0] == "assess_metric"]
    assert len(ends) == 5
    for k, (tr, va) in enumerate(folds):
        T, V = frozenset(Xtr.index[tr]), frozenset(Xtr.index[va])
        inner = [(frozenset(Xtr.index[tr][a]), frozenset(Xtr.index[tr][b])) for a, b in m.inner_cv(k).split(Xtr.iloc[tr], ytr.iloc[tr])]
        expected_sets[("outer", T)] = k
        for j, (a, b) in enumerate(inner):
            expected_sets[("inner", a)] = (k, j)
        seg = EV[seg_start:ends[k] + 1]; seg_start = ends[k] + 1
        fits = [e for e in seg if e[0] == "fit"]; preds = [e for e in seg if e[0] == "predict"]
        # (1) nothing before the very last predict touches a V_k row; all fit/predict rows are inside T_k
        for e in fits: assert e[1] <= T and not e[1] & V, "validation rows used in a fit"
        for e in preds[:-1]: assert set(e[1]) <= T and not set(e[1]) & V
        # (2) refit on all of T_k, then V_k predicted exactly once, last, then assessed
        assert fits[-1][1] == T and set(preds[-1][1]) == V and seg.index(fits[-1]) < seg.index(preds[-1]) < len(seg) - 1
        assert set(seg[-1][1]) == V and seg[-1][0] == "assess_metric"
        assert not [e for e in seg[:seg.index(preds[-1])] if e[0] == "assess_metric"]
        # (3) every inner fit is exactly one inner-training part, repeated once per candidate
        inner_fits = fits[:-1]
        assert len(inner_fits) == 3 * len(cand_list)
        assert {e[1] for e in inner_fits} == {a for a, _ in inner}
        # (4) inner metrics saw only inner-validation rows of T_k
        im = [e for e in seg if e[0] == "inner_metric"]
        assert {frozenset(e[1]) for e in im} == {b for _, b in inner} and len(im) == 3 * len(cand_list)
        # (5) candidates used == the list given (which is the saved/recomputed list)
        assert {e[2] for e in inner_fits} == {params_tuple(c) for c in cand_list}
        # (6) best candidate is the argmax of INNER mean scores only, recomputed independently
        inner_preds = [e for e in preds[:-1]]
        scores = [np.mean([np.mean(p[3]) for p in inner_preds[ci * 3:(ci + 1) * 3]]) for ci in range(len(cand_list))]
        best = int(np.argmax(scores)); assert json.loads(res.loc[k, "best_candidate"]) == cand_list[best] and res.loc[k, "best_index"] == best
        # (7) threshold computed from the best candidate's inner OOF probabilities on T_k only
        th = [e for e in seg if e[0] == "threshold"][0]
        assert len(th[1]) == len(T) and (th[1] == ytr.loc[Xtr.index[tr]].values).all()
        oof = pd.Series(np.nan, index=Xtr.index[tr])
        for e in inner_preds[best * 3:(best + 1) * 3]:
            oof.loc[list(e[1])] = e[3]
        assert np.allclose(th[2], oof.values), "threshold input is not the inner OOF predictions"
        assert seg[-1][2] == res.loc[k, "threshold"]
    # (8) every supervised selection (MI and RF) was fitted on exactly one planned training partition, and all 20 were seen
    calls = list(m.SPY_CALLS)
    assert len(calls) > 0, "no selection calls recorded (vacuous check)"
    seen = set()
    for c in calls:
        key = frozenset(c["index"])
        assert ("outer", key) in expected_sets or ("inner", key) in expected_sets, "selection fitted on an unplanned row set"
        assert not c["y_has_nan"] and c["y_aligned"]
        seen.add(key)
    assert seen == {k[1] for k in expected_sets}, "some planned partitions never had a selection fitted"
    n_sel = len(calls)
    # (9) selection log: 5 outer + 15 inner records, each non-empty
    assert len([r for r in sel_log if r["inner"] is None]) == 5 and len([r for r in sel_log if r["inner"] is not None]) == 15
    assert all(r["selected"] for r in sel_log)
    return dict(candidates=len(cand_list), events=len(EV), distinct_selections=n_sel)


def verify_preprocessing_fit_on_training_only(Xtr, ytr, cfg):
    """Scaler statistics, one-hot categories and pool/traffic levels come from T_0 only (checked on a real LR pipeline minus the classifier)."""
    EV.clear()
    mi, rf = m._SpyScorer("mi"), m._SpyScorer("rf")
    real = m.build_infold_models(cfg["include_nominal"], cfg["use_pagevalues"], cfg["weighted"], mi, rf)["LogisticRegression"]
    tr, va = m.outer_folds(Xtr, ytr)[0]
    T, V = Xtr.iloc[tr], Xtr.iloc[va]
    pipe = spy_pipeline(real).fit(T, ytr.iloc[tr])
    ct = pipe.named_steps["prep"]
    num_cols = ct.transformers_[0][2]
    pool_T = pipe.named_steps["pool"].transform(T)[num_cols]; pool_all = pipe.named_steps["pool"].transform(pd.concat([T, V]))[num_cols]
    sc = ct.named_transformers_["num"]
    assert np.allclose(sc.mean_, pool_T.mean().values) and not np.allclose(sc.mean_, pool_all.mean().values)
    ohe = ct.named_transformers_["nom"]
    for col, cats in zip(ohe.feature_names_in_, ohe.categories_):
        assert set(cats) == set(T[col].unique()), f"one-hot categories for {col} not learned from T_0 only"
    pb = pipe.named_steps["pool"]
    assert set(pb.fit_index_) == set(T.index) and set(pipe.named_steps["select"].fit_index_) == set(T.index)
    return "scaler mean, one-hot categories, traffic levels, pool and selector all fitted on T_0 only"


def verify_real_estimators_copyable():
    """Defect found in Stage 6 (CatBoost cannot be cloned). Check, WITHOUT fitting, that for every experiment, model and candidate
    a fresh copy accepts the candidate's parameters and the base pipeline stays untouched."""
    n = 0
    cands = m.load_search_candidates()
    for exp, cfg in m.EXPERIMENTS.items():
        for name, base in m.build_infold_models(cfg["include_nominal"], cfg["use_pagevalues"], cfg["weighted"]).items():
            before = repr(base.get_params(deep=True).get("clf__cat_features")) + repr(sorted(
                (k, repr(v)) for k, v in base.get_params(deep=True).items() if k.startswith("clf__") and not callable(v)))
            for cand in cands[name]:
                est = ncv.fresh_estimator(lambda: base, cand)
                assert est is not base and est.named_steps["clf"] is not base.named_steps["clf"]
                gp = est.get_params(deep=True)
                assert all(gp[k] == v for k, v in cand.items()), (exp, name, cand)
                n += 1
            after = repr(base.get_params(deep=True).get("clf__cat_features")) + repr(sorted(
                (k, repr(v)) for k, v in base.get_params(deep=True).items() if k.startswith("clf__") and not callable(v)))
            assert before == after, "base pipeline was modified by copying/set_params"
    return f"{n} (experiment, model, candidate) copies OK; base pipelines unchanged; nothing fitted"


def verify_test_protection():
    res = {}
    # runner module imports nothing that can return test rows
    tree = ast.parse(open("src/nested_cv.py", encoding="utf-8").read())
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not (imported | names) & m.TEST_ACCESS_SYMBOLS, "runner references a test-data symbol"
    res["runner_imports"] = sorted(imported)
    # runtime guard refuses a frame containing a test row (index only)
    saved = pd.read_csv(m.ROOT / "data/split_indices.csv")
    test_row = int(saved.loc[saved.split == "test", "row_index"].iloc[0])
    try:
        m.assert_train_only(pd.DataFrame(index=[test_row])); raise RuntimeError("guard did not fire")
    except AssertionError:
        res["assert_train_only"] = "refuses a test row"
    # test loader refuses without a Stage-7 selection record (raises before loading any data)
    assert not (m.ROOT / "data/final_model_selection.json").exists()
    try:
        m.get_final_test_data("anything"); raise RuntimeError("test loader opened")
    except AssertionError:
        res["get_final_test_data"] = "refuses without data/final_model_selection.json"
    assert not (m.ROOT / "data/test_set_access_log.txt").exists()
    res["test_log_exists"] = False
    # threshold logic on a toy example (logic test only, not a model result)
    assert abs(ncv.choose_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) - 0.21) < 1e-9
    res["threshold_toy"] = "ok"
    return res


if __name__ == "__main__":
    Xtr, ytr = m.load_train_raw()
    m.assert_train_only(Xtr)
    cands = m.load_search_candidates()                      # the SAVED file (asserted == recomputation)
    print("test protection:", json.dumps(verify_test_protection()))
    print("real estimators copyable:", verify_real_estimators_copyable())
    print("preprocessing:", verify_preprocessing_fit_on_training_only(Xtr, ytr, m.REFERENCE))
    for name in ("LogisticRegression", "DecisionTree", "RandomForest", "CatBoost"):
        print(name, verify_model(name, cands[name], Xtr, ytr, m.REFERENCE), flush=True)
    # stability summary runs on a log (stub scores -> content meaningless; only the function is exercised)
    X1, y1 = Xtr, ytr
    real = m.build_infold_models(**m.REFERENCE, mi_fn=m._SpyScorer("mi"), rf_fn=m._SpyScorer("rf"))["LogisticRegression"]
    EV.clear(); ncv.choose_threshold = spy_choose
    _, log, _ = ncv.run_nested(lambda: spy_pipeline(real), X1, y1, cands["LogisticRegression"][:1], "t", spy_prob_metric, spy_assess)
    ncv.choose_threshold = _orig_choose
    st = ncv.summarize_stability(log, reference=pd.read_csv(m.ROOT / "data/selected_features.csv")["feature"].tolist())
    print("stability summary keys:", {lvl: sorted(v) for lvl, v in st.items()})
