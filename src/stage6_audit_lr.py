"""Stage 6 audit, Issue 2: Logistic Regression with an extended C range (training portion only; same folds/pipeline/selection).
Writes ONLY to data/stage6_audit/lr_extended/. Existing data/stage6 results and data/search_candidates.json are not touched.
    python src/stage6_audit_lr.py
"""
import sys, json, time, warnings
import numpy as np, pandas as pd
import step5_models as m
import nested_cv as ncv

OUT = m.ROOT / "data/stage6_audit/lr_extended"
C_GRID = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]
CANDS = [{"clf__C": c} for c in C_GRID]
EXPS = ["R", "E1_unweighted", "E2_without_pagevalues", "E3_view_A"]

assert not (m.ROOT / "data/test_set_access_log.txt").exists()
assert not [k for k in m.test_access_surface() if k.startswith(("stage6_audit_lr.py", "nested_cv.py"))]
Xtr, ytr = m.load_train_raw(); m.assert_train_only(Xtr)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "run_config.json").write_text(json.dumps(dict(c_grid=C_GRID, scoring="average_precision", inner_splits=3, outer_splits=5,
    seed=m.SEED, fold_plan_hash=m.plan_hash(m.fold_plan(Xtr, ytr)), original_grid=m.PARAM_GRIDS["LogisticRegression"]), indent=1))
for exp in EXPS:
    cfg = m.EXPERIMENTS[exp]
    base = m.build_infold_models(cfg["include_nominal"], cfg["use_pagevalues"], cfg["weighted"])["LogisticRegression"]
    t0 = time.time(); print(f"[start] {exp}", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res, sel_log, cand_df = ncv.run_nested(lambda: base, Xtr, ytr, CANDS, tag=f"audit|{exp}|LR")
    for df in (res, cand_df):
        df.insert(0, "experiment", exp)
    d = OUT / exp; d.mkdir(exist_ok=True)
    res.to_csv(d / "fold_metrics.csv", index=False); cand_df.to_csv(d / "candidate_results.csv", index=False)
    ncv.save_selection_log(sel_log, d / "selection_log.csv")
    print(f"[done ] {exp} {time.time()-t0:.0f}s AP mean={res.average_precision.mean():.4f} best C per fold="
          f"{[json.loads(c)['clf__C'] for c in res.best_candidate]}", flush=True)
assert not (m.ROOT / "data/test_set_access_log.txt").exists()
