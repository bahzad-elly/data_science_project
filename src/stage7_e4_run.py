"""Stage 7 supplementary scenario E4: PageValues family AND ExitRates, BounceRates (and BounceExitGap, derived from them) removed
BEFORE in-fold selection. Same folds/pipeline/tuning/threshold rule as Stage 6 (training portion only). Output: data/stage7/e4/."""
import sys, json, time, warnings, datetime
import numpy as np, pandas as pd
import step5_models as m, feature_pool as fp, nested_cv as ncv
E4_DROP = ["BounceRates", "ExitRates", "BounceExitGap"]
OUT = m.ROOT / "data/stage7/e4"
LR_C = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]


class PoolBuilderE4(fp.PoolBuilder):
    def __init__(self, include_nominal=True):
        super().__init__(include_nominal=include_nominal, use_pagevalues=False)

    def transform(self, X):
        out = super().transform(X)
        return out.drop(columns=E4_DROP)


def build(model):
    base = m.build_infold_models(True, False, True)[model]
    base.set_params(pool=PoolBuilderE4(include_nominal=True))
    return base


if __name__ == "__main__":
    assert not (m.ROOT / "data/test_set_access_log.txt").exists()
    assert not [k for k in m.test_access_surface() if k.startswith(("stage7_e4_run.py", "nested_cv.py"))]
    Xtr, ytr = m.load_train_raw(); m.assert_train_only(Xtr)
    cands = m.load_search_candidates(); cands["LogisticRegression"] = [{"clf__C": c} for c in LR_C]
    cols = PoolBuilderE4().fit(Xtr).transform(Xtr).columns
    assert not any(c in cols for c in E4_DROP + list(m.PAGEVALUE_FAMILY)), "E4 pool still contains removed columns"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run_config.json").write_text(json.dumps(dict(scenario="E4: no PageValues family, no ExitRates/BounceRates/BounceExitGap", pool_columns=len(cols),
                                                         plan_hash=m.plan_hash(m.fold_plan(Xtr, ytr)), lr_grid=LR_C), indent=1))
    for model in ["LogisticRegression", "DecisionTree", "RandomForest", "CatBoost"]:
        d = OUT / model
        if (d / "meta.json").exists(): print("[resume]", model, flush=True); continue
        d.mkdir(exist_ok=True); t0 = time.time(); print("[start]", model, datetime.datetime.now().strftime("%H:%M:%S"), flush=True)
        base = build(model)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res, sel_log, cand_df = ncv.run_nested(lambda: base, Xtr, ytr, cands[model], tag=f"E4|{model}")
        for df in (res, cand_df):
            df.insert(0, "model", model); df.insert(0, "experiment", "E4_no_pv_exit_bounce")
        res.to_csv(d / "fold_metrics.csv", index=False); cand_df.to_csv(d / "candidate_results.csv", index=False)
        ncv.save_selection_log(sel_log, d / "selection_log.csv")
        (d / "meta.json").write_text(json.dumps(dict(status="ok", seconds=round(time.time() - t0, 1))))
        print(f"[done ] {model} {time.time()-t0:.0f}s AP={res.average_precision.mean():.4f}", flush=True)
    assert not (m.ROOT / "data/test_set_access_log.txt").exists()
