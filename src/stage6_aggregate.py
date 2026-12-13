"""Aggregate Stage-6 results (reads data/stage6/results/*; writes summary tables). No model is fitted here."""
import json, itertools
import numpy as np, pandas as pd
from pathlib import Path
import step5_models as m
import nested_cv as ncv

OUT = m.ROOT / "data/stage6"; RES = OUT / "results"
PROB = ["average_precision", "roc_auc"]; THR = ["precision", "recall", "f1", "balanced_accuracy"]; ALL = PROB + THR
MODELS = ["LogisticRegression", "DecisionTree", "RandomForest", "CatBoost"]
EXPS = ["R", "E1_unweighted", "E2_without_pagevalues", "E3_view_A"]


def load():
    fm, cr, meta, sel = [], [], [], {}
    for d in sorted(RES.iterdir()):
        mt = json.loads((d / "meta.json").read_text()); meta.append(mt)
        if mt["status"] != "ok":
            continue
        fm.append(pd.read_csv(d / "fold_metrics.csv")); cr.append(pd.read_csv(d / "candidate_results.csv"))
        if (d / "selection_log.csv").exists():
            sel[(mt["experiment"], mt["model"])] = pd.read_csv(d / "selection_log.csv")
    return pd.concat(fm, ignore_index=True), pd.concat(cr, ignore_index=True), meta, sel


def main():
    fm, cr, meta, sel = load()
    fm.to_csv(OUT / "all_fold_metrics.csv", index=False); cr.to_csv(OUT / "all_candidate_results.csv", index=False)
    # best hyper-parameters per outer fold + how often each candidate won
    bh = fm[["experiment", "model", "outer", "best_index", "best_candidate", "threshold"]]
    bh.to_csv(OUT / "best_hyperparameters_and_thresholds.csv", index=False)
    cnt = fm.groupby(["experiment", "model", "best_candidate"]).size().rename("folds_won").reset_index()
    cnt.to_csv(OUT / "best_hyperparameter_counts.csv", index=False)
    # summary mean +- sd over 5 outer folds
    g = fm.groupby(["experiment", "model"])
    summ = g[ALL + ["threshold", "n_selected_features"]].agg(["mean", "std"]); summ.columns = ["_".join(c) for c in summ.columns]
    summ = summ.reset_index(); summ.to_csv(OUT / "summary_by_experiment_model.csv", index=False)
    # paired effects of the single changed factor (same outer folds)
    rows = []
    for exp, factor in (("E1_unweighted", "class weights (weighted -> unweighted)"), ("E2_without_pagevalues", "PageValues family removed"),
                        ("E3_view_A", "nominal columns removed (view B -> A)"), ("R_fixed_stage4", "Stage-4 fixed features instead of in-fold selection")):
        for mo in MODELS:
            a = fm[(fm.experiment == exp) & (fm.model == mo)].sort_values("outer"); b = fm[(fm.experiment == "R") & (fm.model == mo)].sort_values("outer")
            if a.empty or b.empty:
                continue
            for met in ALL:
                d = a[met].values - b[met].values
                rows.append(dict(experiment=exp, changed_factor=factor, model=mo, metric=met, mean_diff_vs_R=d.mean(), sd_diff=d.std(ddof=1),
                                 folds_higher=int((d > 0).sum()), folds_lower=int((d < 0).sum()), n_folds=len(d)))
    pd.DataFrame(rows).to_csv(OUT / "paired_experiment_effects.csv", index=False)
    # paired model comparison inside each experiment
    rows = []
    for exp in EXPS:
        for a_, b_ in itertools.combinations(MODELS, 2):
            a = fm[(fm.experiment == exp) & (fm.model == a_)].sort_values("outer"); b = fm[(fm.experiment == exp) & (fm.model == b_)].sort_values("outer")
            if a.empty or b.empty:
                continue
            for met in PROB + ["f1"]:
                d = a[met].values - b[met].values
                rows.append(dict(experiment=exp, model_a=a_, model_b=b_, metric=met, mean_diff_a_minus_b=d.mean(), sd_diff=d.std(ddof=1),
                                 folds_a_higher=int((d > 0).sum()), n_folds=len(d)))
    pd.DataFrame(rows).to_csv(OUT / "paired_model_comparison.csv", index=False)
    # feature selection frequency / stability per experiment (+ cross-model consistency)
    ref = pd.read_csv(m.ROOT / "data/selected_features.csv")["feature"].tolist()
    stab_rows, consistency = [], {}
    for exp in EXPS:
        logs = {mo: sel[(exp, mo)] for mo in MODELS if (exp, mo) in sel}
        if not logs:
            continue
        key = lambda df: {(int(r.outer), None if pd.isna(r.inner) else int(r.inner)): r.selected for r in df.itertuples()}
        keys = {mo: key(df) for mo, df in logs.items()}
        first = next(iter(keys.values()))
        consistency[exp] = all(k == first for k in keys.values())
        sl = [dict(outer=o, inner=i, selected=s.split("|")) for (o, i), s in first.items()]
        st = ncv.summarize_stability(sl, reference=ref)
        for lvl, v in st.items():
            v["frequency"].rename("frequency").to_frame().assign(experiment=exp, level=lvl).to_csv(OUT / f"selection_frequency_{exp}_{lvl}.csv")
            stab_rows.append(dict(experiment=exp, level=lvl, n_fits=v["n_fits"], mean_pairwise_jaccard=v["mean_jaccard"],
                                  size_min=v["size_min_mean_max"][0], size_mean=v["size_min_mean_max"][1], size_max=v["size_min_mean_max"][2],
                                  n_core=len(v["core"]), n_unstable=len(v["unstable"]), overlap_with_stage4_list=v["overlap_with_reference"],
                                  core="|".join(v["core"]), unstable="|".join(v["unstable"])))
    pd.DataFrame(stab_rows).to_csv(OUT / "selection_stability.csv", index=False)
    (OUT / "selection_consistency_across_models.json").write_text(json.dumps(consistency, indent=1))
    # warnings + timing
    w = [dict(experiment=mt["experiment"], model=mt["model"], **x) for mt in meta if mt["status"] == "ok" for x in mt["warnings"]]
    pd.DataFrame(w, columns=["experiment", "model", "category", "message", "count"]).to_csv(OUT / "warnings_summary.csv", index=False)
    tm = pd.DataFrame([{k: mt.get(k) for k in ("experiment", "model", "status", "seconds", "n_candidates", "selections_computed", "selections_cache_hits")} for mt in meta])
    tm.to_csv(OUT / "execution_summary.csv", index=False)
    return summ, consistency, tm


if __name__ == "__main__":
    summ, cons, tm = main()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(tm.to_string()); print(cons)
