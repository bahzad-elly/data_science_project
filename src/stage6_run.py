"""
Stage 6 driver: nested CV (nested_cv.py) for experiments x models on the TRAINING portion only.
    python src/stage6_run.py --smoke      # R x LogisticRegression only
    python src/stage6_run.py --baseline   # fixed-Stage-4 features, experiment R only (selection-bias reference)
    python src/stage6_run.py --full       # all 4 experiments x 4 models (resumable: finished pairs are reloaded, not re-run)
Never touches the test set: only load_train_raw() is used; assert_train_only() is enforced inside the runner.
Failures are recorded to disk and reported; they are never silently skipped.
"""
import sys, json, time, platform, warnings, traceback, collections, datetime, os
from pathlib import Path
import numpy as np, pandas as pd
import sklearn, catboost
from sklearn.base import clone
import step5_models as m
import nested_cv as ncv

OUT = m.ROOT / "data/stage6"
RES = OUT / "results"
MODELS = ["LogisticRegression", "DecisionTree", "RandomForest", "CatBoost"]
EXPERIMENT_ORDER = ["R", "E1_unweighted", "E2_without_pagevalues", "E3_view_A"]


def write_run_config(Xtr, ytr, cands):
    cfg = dict(
        started=datetime.datetime.now().isoformat(timespec="seconds"),
        python=platform.python_version(), platform=platform.platform(), cpu_count=os.cpu_count(),
        versions=dict(numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, catboost=catboost.__version__),
        seeds=dict(global_seed=m.SEED, outer_cv=f"StratifiedKFold(5, shuffle, random_state={m.SEED})",
                   inner_cv=f"StratifiedKFold(3, shuffle, random_state={m.SEED}+outer_fold)",
                   selection_mi_rf=m.SEED, classifiers=m.SEED, candidate_sampling=m.SEED),
        tuning=m.TUNING, threshold_policy=m.THRESHOLD_POLICY, threshold_grid=[float(ncv.THRESHOLD_GRID[0]), float(ncv.THRESHOLD_GRID[-1]), len(ncv.THRESHOLD_GRID)],
        selection_rule=dict(corr=0.95, top_k=20, rf_min_importance=0.01, mi="mutual_info_classif(random_state=42)",
                            rf="RandomForest(300, balanced, min_samples_leaf=3, random_state=42)"),
        experiments={k: v for k, v in m.EXPERIMENTS.items()}, reference=m.REFERENCE,
        search_budget=m.search_summary(), candidate_counts={k: len(v) for k, v in cands.items()},
        n_train_rows=len(Xtr), positive_rate_train=float(ytr.mean()), fold_plan_hash=m.plan_hash(m.fold_plan(Xtr, ytr)),
        test_log_exists_at_start=(m.ROOT / "data/test_set_access_log.txt").exists(),
        note="unequal search budgets: LR 4/4 exhaustive, DT 12/12 exhaustive, RF 12/18 sampled, CatBoost 12/27 sampled",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run_config.json").write_text(json.dumps(cfg, indent=1, default=str))


def summarize_warnings(wlist):
    c = collections.Counter((w.category.__name__, str(w.message)[:200]) for w in wlist)
    return [dict(category=k[0], message=k[1], count=v) for k, v in c.most_common()]


def sanity(res, base_rate, check_selected=True):
    """Defect detectors (not performance claims): finite values, complete folds, thresholds on the grid, features selected."""
    num = ["average_precision", "roc_auc", "precision", "recall", "f1", "balanced_accuracy", "threshold"]
    assert len(res) == 5, "missing outer folds"
    assert np.isfinite(res[num].values).all(), "non-finite metric"
    assert res.threshold.between(0.01, 0.99).all()
    if check_selected:
        assert (res.n_selected_features.fillna(0) > 0).all(), "no features selected"
    assert (res.roc_auc > 0.5).all() and (res.average_precision > base_rate * 0.8).all(), "metrics at/below chance: pipeline suspect"


def baseline_pipeline(model, cfg):
    """Fixed Stage-4 features (selected using ALL training labels), same model settings; CatBoost wrapped so the candidate keys
    ('clf__...') are identical to the primary pipelines."""
    X0, _ = m.load_baseline_train(cfg["include_nominal"], cfg["use_pagevalues"])
    est = m.build_models(X0, cfg["weighted"])[model]
    if model == "CatBoost":
        from sklearn.pipeline import Pipeline
        est = Pipeline([("clf", est)])
    return est, X0


def run_pair(exp, model, Xtr, ytr, cands, base_rate, baseline=False):
    d = RES / f"{exp}__{model}"
    if (d / "meta.json").exists() and json.loads((d / "meta.json").read_text()).get("status") == "ok":
        print(f"[resume] {exp} x {model}: already complete", flush=True); return "resumed"
    d.mkdir(parents=True, exist_ok=True)
    cfg = m.EXPERIMENTS[exp.replace("_fixed_stage4", "")]
    if baseline:
        base, Xtr = baseline_pipeline(model, cfg)
        m.assert_train_only(Xtr)
        assert (Xtr.index == m.load_train_raw()[0].index).all()          # same rows -> same folds as the primary runs
    else:
        base = m.build_infold_models(cfg["include_nominal"], cfg["use_pagevalues"], cfg["weighted"])[model]
    t0 = time.time(); stats0 = dict(m.fp.SELECTION_STATS)
    print(f"[start] {exp} x {model}  candidates={len(cands[model])}  {datetime.datetime.now():%H:%M:%S}", flush=True)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        res, sel_log, cand_df = ncv.run_nested(lambda: base, Xtr, ytr, cands[model], tag=f"{exp}|{model}")
    sanity(res, base_rate, check_selected=not baseline)
    res.insert(0, "model", model); res.insert(0, "experiment", exp)
    cand_df.insert(0, "model", model); cand_df.insert(0, "experiment", exp)
    res.to_csv(d / "fold_metrics.csv", index=False); cand_df.to_csv(d / "candidate_results.csv", index=False)
    ncv.save_selection_log(sel_log, d / "selection_log.csv")
    meta = dict(status="ok", experiment=exp, model=model, seconds=round(time.time() - t0, 1), n_candidates=len(cands[model]),
                selections_computed=m.fp.SELECTION_STATS["computed"] - stats0["computed"],
                selections_cache_hits=m.fp.SELECTION_STATS["cache_hits"] - stats0["cache_hits"],
                warnings=summarize_warnings(wl), finished=datetime.datetime.now().isoformat(timespec="seconds"))
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[done ] {exp} x {model}  {meta['seconds']}s  warnings={sum(w['count'] for w in meta['warnings'])}  "
          f"AP mean={res.average_precision.mean():.4f}", flush=True)
    return "ok"


def main(mode):
    assert not (m.ROOT / "data/test_set_access_log.txt").exists(), "test set was opened before Stage 6 finished"
    surf = m.test_access_surface()
    assert not [k for k in surf if k.startswith(("stage6_run.py", "nested_cv.py"))], f"Stage-6 code references test-data loaders: {surf}"
    Xtr, ytr = m.load_train_raw(); m.assert_train_only(Xtr)
    cands = m.load_search_candidates()
    if mode != "baseline":
        write_run_config(Xtr, ytr, cands)
    pairs = [("R", "LogisticRegression")] if mode == "smoke" else \
            [("R_fixed_stage4", mo) for mo in MODELS] if mode == "baseline" else [(e, mo) for e in EXPERIMENT_ORDER for mo in MODELS]
    failures = []
    for exp, model in pairs:
        try:
            run_pair(exp, model, Xtr, ytr, cands, float(ytr.mean()), baseline=(mode == "baseline"))
        except Exception as e:
            tb = traceback.format_exc()
            d = RES / f"{exp}__{model}"; d.mkdir(parents=True, exist_ok=True)
            (d / "meta.json").write_text(json.dumps(dict(status="FAILED", experiment=exp, model=model, error=repr(e), traceback=tb), indent=1))
            failures.append((exp, model, repr(e)))
            print(f"[FAILED] {exp} x {model}: {e!r}\n{tb}", flush=True)
            if mode == "smoke":
                raise
    assert not (m.ROOT / "data/test_set_access_log.txt").exists()
    (OUT / ("failures_baseline.json" if mode == "baseline" else "failures.json")).write_text(json.dumps(failures, indent=1))
    print("FAILURES:", failures if failures else "none", flush=True)
    return failures


if __name__ == "__main__":
    mode = "smoke" if "--smoke" in sys.argv else "full" if "--full" in sys.argv else "baseline" if "--baseline" in sys.argv else None
    assert mode, "use --smoke, --full or --baseline"
    sys.exit(1 if main(mode) else 0)
