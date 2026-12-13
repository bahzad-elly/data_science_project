"""
Stage 6 runner (WRITTEN IN THE AUDIT, NOT EXECUTED ON REAL DATA).  It never loads test data: it only receives training rows and
calls assert_train_only().  It must not import or call anything that returns test rows (checked by test_access_surface()).

Two-phase design makes label leakage structurally impossible:
  tune_and_freeze(Xt, yt, ...)  receives ONLY the outer-training rows T_k (V_k is not an argument)  -> steps 1-4
  assess(frozen, Xv, yv, ...)   receives V_k only after the pipeline, hyper-parameters and threshold are frozen -> step 5
"""
import time, json, copy
import numpy as np, pandas as pd
from step5_models import (outer_folds, inner_cv, assert_train_only, SEED, TUNING, THRESHOLD_POLICY)

THRESHOLD_GRID = np.linspace(0.01, 0.99, 99)


def choose_threshold(y_true, p, grid=THRESHOLD_GRID):
    """argmax-F1 threshold on the supplied (inner OOF) probabilities. Ties -> smallest threshold (np.argmax)."""
    y_true = np.asarray(y_true).astype(bool); p = np.asarray(p, float)
    assert not np.isnan(p).any(), "OOF probabilities incomplete"
    f1 = []
    for t in grid:
        pred = p >= t
        tp = np.sum(pred & y_true); fp_ = np.sum(pred & ~y_true); fn = np.sum(~pred & y_true)
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp_ + fn))
    return float(grid[int(np.argmax(f1))])


def default_prob_metric(y, p):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p))


def default_assess_metrics(y, p, thr):
    from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score, recall_score, f1_score,
                                 balanced_accuracy_score)
    pred = (np.asarray(p) >= thr).astype(int)
    return dict(average_precision=float(average_precision_score(y, p)), roc_auc=float(roc_auc_score(y, p)),
                precision=float(precision_score(y, pred, zero_division=0)), recall=float(recall_score(y, pred)),
                f1=float(f1_score(y, pred)), balanced_accuracy=float(balanced_accuracy_score(y, pred)), threshold=float(thr))


def fresh_estimator(make_pipeline, params=None):
    """Independent, UNFITTED copy of the pipeline with the candidate's parameters set. Uses deepcopy instead of
    sklearn.base.clone because CatBoostClassifier modifies constructor arguments (cat_features) and therefore cannot be cloned.
    For unfitted estimators the two are equivalent; the base pipeline returned by make_pipeline() is never fitted."""
    est = copy.deepcopy(make_pipeline())
    if params:
        est.set_params(**params)
    return est


def _selected(est):
    sel = est.named_steps.get("select") if hasattr(est, "named_steps") else None
    return list(sel.selected_) if sel is not None else None


def tune_and_freeze(make_pipeline, Xt, yt, k, candidates, prob_metric=default_prob_metric, sel_log=None, tag=""):
    """Steps 1-4 on the outer-training rows Xt/yt ONLY."""
    assert_train_only(Xt)
    inner = list(inner_cv(k).split(Xt, yt))
    scores, oofs, all_fold_scores = [], [], []
    for ci, cand in enumerate(candidates):
        oof = np.full(len(Xt), np.nan); fold_scores = []
        for j, (itr, iva) in enumerate(inner):
            est = fresh_estimator(make_pipeline, cand)
            est.fit(Xt.iloc[itr], yt.iloc[itr])                              # pool, selection, preprocessing, classifier: inner-train only
            p = est.predict_proba(Xt.iloc[iva])[:, 1]
            oof[iva] = p
            fold_scores.append(prob_metric(yt.iloc[iva], p))                  # inner-validation score (an inner-CV result)
            if sel_log is not None and ci == 0:                               # selection does not depend on the candidate
                sel_log.append(dict(tag=tag, outer=k, inner=j, selected=_selected(est), n_fit=len(itr)))
        scores.append(float(np.mean(fold_scores))); oofs.append(oof); all_fold_scores.append([float(v) for v in fold_scores])
    best = int(np.argmax(scores))                                             # step 1: ONLY inner-CV scores decide (first max wins)
    thr = choose_threshold(yt.values, oofs[best])                             # step 2: ONLY inner out-of-fold predictions on T_k
    final = fresh_estimator(make_pipeline, candidates[best]).fit(Xt, yt)  # step 3: refit on all of T_k
    if sel_log is not None:
        sel_log.append(dict(tag=tag, outer=k, inner=None, selected=_selected(final), n_fit=len(Xt)))
    return dict(model=final, best_candidate=candidates[best], best_index=best, threshold=thr, inner_scores=scores,
                inner_fold_scores=all_fold_scores)   # step 4: frozen


def assess(frozen, Xv, yv, assess_metrics=default_assess_metrics):
    """Step 5: V_k is used here and only here, with the frozen model and frozen threshold."""
    assert_train_only(Xv)
    p = frozen["model"].predict_proba(Xv)[:, 1]
    return assess_metrics(yv, p, frozen["threshold"])


def run_nested(make_pipeline, X, y, candidates, tag="", prob_metric=default_prob_metric, assess_metrics=default_assess_metrics):
    """Full nested CV for ONE (experiment, model). X, y must be the training portion (guarded).
    Returns (outer-fold results, selection log, per-candidate inner results)."""
    assert_train_only(X)
    sel_log, results, cand_rows = [], [], []
    for k, (tr, va) in enumerate(outer_folds(X, y)):
        t0 = time.time()
        frozen = tune_and_freeze(make_pipeline, X.iloc[tr], y.iloc[tr], k, candidates, prob_metric, sel_log, tag)
        t_tune = time.time() - t0
        res = assess(frozen, X.iloc[va], y.iloc[va], assess_metrics)
        n_sel = len([r for r in sel_log if r["outer"] == k and r["inner"] is None and r["selected"]][-1]["selected"])             if any(r["outer"] == k and r["inner"] is None and r["selected"] for r in sel_log) else None
        results.append(dict(outer=k, n_train=len(tr), n_val=len(va), best_index=frozen["best_index"],
                            best_candidate=json.dumps(frozen["best_candidate"]), n_selected_features=n_sel,
                            seconds_tune_and_refit=round(t_tune, 1), **res))
        for ci, cand in enumerate(candidates):
            cand_rows.append(dict(outer=k, candidate_index=ci, params=json.dumps(cand),
                                  inner_fold_scores=json.dumps(frozen["inner_fold_scores"][ci]),
                                  inner_mean_average_precision=frozen["inner_scores"][ci], is_best=(ci == frozen["best_index"])))
    return pd.DataFrame(results), sel_log, pd.DataFrame(cand_rows)


def summarize_stability(sel_log, reference=None):
    """Selection frequency and stability, separately for outer-training fits (n=5) and inner-training fits (n=15).
    Per feature: frequency = share of fits that selected it. Per level: mean pairwise Jaccard similarity, min/mean/max set size,
    features always selected ('core'), sometimes selected ('unstable'), and overlap with the Stage-4 fixed list (reference)."""
    import itertools
    out = {}
    for level, rows in (("outer", [r for r in sel_log if r["inner"] is None]), ("inner", [r for r in sel_log if r["inner"] is not None])):
        sets = [frozenset(r["selected"]) for r in rows if r["selected"] is not None]
        if not sets:
            continue
        freq = pd.Series({f: sum(f in s for s in sets) / len(sets) for f in sorted(set().union(*sets))}).sort_values(ascending=False)
        jac = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]
        out[level] = dict(n_fits=len(sets), frequency=freq, mean_jaccard=float(np.mean(jac)) if jac else 1.0,
                          size_min_mean_max=(min(map(len, sets)), float(np.mean(list(map(len, sets)))), max(map(len, sets))),
                          core=list(freq.index[freq == 1.0]), unstable=list(freq.index[freq < 1.0]),
                          overlap_with_reference=(None if reference is None else
                                                  float(np.mean([len(s & set(reference)) / len(set(reference)) for s in sets]))))
    return out


def save_selection_log(sel_log, path):
    pd.DataFrame([dict(r, selected="|".join(r["selected"] or [])) for r in sel_log]).to_csv(path, index=False)
