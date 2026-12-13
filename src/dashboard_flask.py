"""
Stages 8-9 (web version): Flask dashboard for the Online Shoppers purchase-intention project.

    python src/dashboard_flask.py                # starts http://127.0.0.1:5000 and opens the browser
    python src/dashboard_flask.py --no-browser   # start without opening the browser
    python src/dashboard_flask.py --selftest     # automatic checks with Flask's test client, then exit

Everything shown comes from saved outputs (data/stage7/*, figures/*, models/*). Nothing is trained or evaluated here and the test set is
never opened: the prediction page only uses the saved model, the example buttons only read TRAINING rows.
"""
import sys, json, threading, webbrowser
from pathlib import Path
import numpy as np, pandas as pd
from flask import Flask, jsonify, render_template, request, send_from_directory, abort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))                         # the pickled pipeline refers to step5_models / feature_pool
import web_charts

S7 = ROOT / "data/stage7"; MOD = ROOT / "models"; WEB = ROOT / "src/web"
THRESHOLD = 0.45
MODELS = ["LogisticRegression", "DecisionTree", "RandomForest", "CatBoost"]
MODEL_LABEL = {"LogisticRegression": "Logistic Regression", "DecisionTree": "Decision Tree", "RandomForest": "Random Forest", "CatBoost": "CatBoost"}

app = Flask(__name__, template_folder=str(WEB / "templates"), static_folder=str(WEB / "static"))
STATE = {}


def load_state():
    T = json.loads((S7 / "test_results.json").read_text()); meta = json.loads((MOD / "final_model_meta.json").read_text())
    cmp = {s: pd.read_csv(S7 / f"comparison_{s}.csv").set_index("model").loc[MODELS] for s in ["E2", "R", "E4"]}
    tables = {}
    for s, d in cmp.items():
        tables[s] = [dict(model=MODEL_LABEL[m], final=(m == "RandomForest"),
                          **{k: f"{d.loc[m, k + '_mean']:.3f} ± {d.loc[m, k + '_std']:.3f}" for k in ["average_precision", "roc_auc", "f1", "precision", "recall"]}) for m in MODELS]
    imp = pd.read_csv(MOD / "final_model_feature_importance.csv", index_col=0).importance
    STATE.update(T=T, meta=meta, cmp=cmp, tables=tables, model=None, imp=imp, charts_ok=False)
    cv = cmp["E2"].loc["RandomForest"]
    STATE["kpis"] = [dict(name=n, test=f"{T[k]:.3f}", cv=f"{cv[k + '_mean']:.3f} ± {cv[k + '_std']:.3f}", ci=f"{T[k + '_ci95'][0]:.3f} – {T[k + '_ci95'][1]:.3f}")
                     for n, k in [("Average Precision", "average_precision"), ("ROC-AUC", "roc_auc"), ("F1", "f1"), ("Precision", "precision"), ("Recall", "recall")]]
    web_charts.build_all(WEB / "static/charts"); STATE["charts_ok"] = True


EDA = [
    ("01_target.png", "Target distribution", "Share of sessions that ended in a purchase (Revenue = 1): about 15.6 %. The classes are imbalanced, so accuracy alone would be misleading; Average Precision, F1, precision and recall are used."),
    ("02_month.png", "Purchase rate by month", "Share of purchasing sessions per month. Only 10 months occur in the data (no January or April). Descriptive only: one year of data does not show causes."),
    ("03_visitor.png", "Purchase rate by visitor type", "Share of purchasing sessions for new, returning and other visitors."),
    ("04_corr.png", "Correlation matrix", "Pearson correlations between the numeric raw features and Revenue (last row). PageValues has by far the strongest link with Revenue (0.5). BounceRates/ExitRates and ProductRelated/its duration are strongly correlated with each other (0.9)."),
    ("05_boxplots.png", "Features by class", "Box-plots of PageValues, ProductRelated_Duration and ExitRates for non-buyers (0) and buyers (1): buyers have higher PageValues and lower ExitRates; all three are strongly right-skewed with many outliers, which were kept."),
    ("06_feature_importance.png", "Stage 4 feature ranking (with PageValues)", "Stage 4 ranking on the training portion WITH PageValues in the pool (Random Forest importance and mutual information). It is not the ranking of the final model, which excludes PageValues (see Features)."),
]

REQUIREMENTS = [
    (1, "Problem definition", "Explain the problem and why it is important.",
     "Predict whether an online-shopping session ends in a purchase (Revenue = 1). Matters for understanding which browsing behaviour goes with buying and for planning in online shops. Only 15.6 % of sessions are purchases, so accuracy is not used as the main metric.", "Overview · reports/step1 (Kurdish)"),
    (2, "Dataset", "Collect a suitable dataset and explain its source.",
     "UCI “Online Shoppers Purchasing Intention Dataset” (Sakar & Kastro 2018; Sakar et al. 2019, CC BY 4.0): 12,330 sessions × 18 attributes over one year.", "Overview · Data & EDA · reports/step2 (Kurdish)"),
    (3, "Data cleaning (EDA)", "Explore, clean and prepare the data: missing values, duplicates, incorrect data.",
     "No missing values; 125 exact duplicates removed (12,205 sessions); “June” normalised; extreme but plausible durations kept; correlations, class balance, month and visitor analysis.", "Data & EDA · reports/step3 (Kurdish)"),
    (4, "Feature engineering & selection", "Create useful features and select the most important ones.",
     "Engineered totals, ratios, log durations and indicators. Selection (correlation filter → mutual information + Random Forest importance → top 20) is done inside every training fold to avoid leakage; the final model uses 21 selected features + 6 categorical columns.", "Features · reports/step4 (Kurdish)"),
    (5, "Proposed model", "Select and explain the model; understand how it works.",
     "Random Forest (500 trees, class-balanced, threshold 0.45), explained with its mathematics: bootstrap, random feature subsets, Gini gain, averaging and variance reduction.", "Model · reports/Random_Forest_Explained.md"),
    (6, "Training and testing", "Train and test with suitable data and metrics.",
     "Stratified 80/20 split; nested 5×3 cross-validation on the training part; Average Precision, ROC-AUC, precision, recall, F1 and confusion matrix; the final model was tested once on 2,441 held-out sessions.", "Final test · Comparison"),
    (7, "Comparison", "Compare with at least one existing model; explain differences and improvements.",
     "Compared with Logistic Regression, Decision Tree and CatBoost on identical folds. Random Forest and CatBoost are about 0.05–0.065 Average Precision above the other two (all 5 folds) and are practically tied with each other.", "Comparison · Scenarios"),
    (8, "Python GUI dashboard", "Clear, simple, functional dashboard with few colours.",
     "This Flask web dashboard: one sidebar, one accent colour, ten sections and a prediction form with input validation.", "this application"),
    (9, "Results & visualization", "Show data analysis, graphs, model outputs, testing results and comparisons.",
     "Class balance, EDA figures, feature importance, model and scenario comparisons, final test metrics, confusion matrix, ROC and Precision–Recall curves — each with a title, labelled axes and a short explanation; validation and test results are labelled separately.", "all sections"),
    (10, "Final presentation", "Demonstrate the dashboard, explain methods and results, answer questions.",
     "17-slide presentation with speaker notes, a speaking guide, 28 prepared instructor questions with answers, a Random Forest explanation and a demo guide.", "presentation/ · reports/"),
]

LIMITS = [
    ("PageValues availability is unresolved", "PageValues is a Google Analytics page-level value built from purchases. It is not a copy of the label (959 training non-buyers have PageValues > 0 and 298 buyers have 0), but whether it exists at prediction time, and whether the session's own purchase is inside it, cannot be shown from the data. Therefore the primary scenario E2 removes it and the with-PageValues scenario R is secondary only."),
    ("ExitRates and BounceRates are also uncertain", "They are Google Analytics page-level metrics with the same unverified availability. The final model uses them; the supplementary scenario E4 shows that removing them costs only about 0.02 Average Precision."),
    ("Completed sessions only", "The data are whole-session totals. The model has not been validated for predicting while a session is still running."),
    ("Scores are not probabilities", "Class weights distort the Random Forest output. It ranks sessions and, with the 0.45 threshold, gives a yes/no decision; calibration would be needed to read it as a probability of purchase."),
    ("Random Forest ≈ CatBoost", "The Average Precision difference (0.006) is smaller than the fold-to-fold noise. Random Forest was chosen for lower tuning cost (≈ 6×), simplicity and stable settings, not for a meaningful accuracy advantage. Tuning budgets also differed between models."),
    ("Stage 3 looked at all labels", "The exploratory analysis computed label-conditional statistics (purchase rate by month and visitor type, correlation with Revenue, box-plots by class) on every cleaned row, including rows later held out as the test set. No cleaning rule or feature was defined from them, but the test set was not completely label-blind."),
    ("Modest absolute performance", "Without PageValues the test Average Precision is 0.373 against a base rate of 0.156; at threshold 0.45 about 2.2 false alarms occur per true buyer."),
    ("Scope of the data", "One shop, about ten months (no January or April), no time-based split. Cross-validation results were used to choose the model and are mildly optimistic; the single test evaluation is the final estimate."),
]


@app.route("/")
def index():
    s = STATE; m = s["meta"]
    return render_template("index.html", T=s["T"], kpis=s["kpis"], tables=s["tables"], requirements=REQUIREMENTS, limits=LIMITS, eda=EDA,
                           levels=m["categorical_levels"], threshold=THRESHOLD, n_selected=m["n_selected"],
                           top_features=[(i.replace("nominal:", ""), float(v)) for i, v in s["imp"].head(5).items()])


@app.route("/figures/<path:name>")
def figures(name):
    if name not in {e[0] for e in EDA}: abort(404)
    return send_from_directory(ROOT / "figures", name)


# ---------------- prediction ----------------
def get_model():
    if STATE["model"] is None:
        import joblib; STATE["model"] = joblib.load(MOD / "final_random_forest.joblib")
    return STATE["model"]


def validate(p):
    """Returns (row, errors, warnings). Errors block the prediction; warnings do not."""
    meta = STATE["meta"]; errs, warns, row = [], [], {}
    labels = {"Administrative": "Administrative pages", "Informational": "Informational pages", "ProductRelated": "Product-related pages",
              "Administrative_Duration": "Administrative time", "Informational_Duration": "Informational time", "ProductRelated_Duration": "Product time",
              "BounceRates": "BounceRates", "ExitRates": "ExitRates"}
    for k, kind in [("Administrative", int), ("Informational", int), ("ProductRelated", int), ("Administrative_Duration", float), ("Informational_Duration", float),
                    ("ProductRelated_Duration", float), ("BounceRates", float), ("ExitRates", float)]:
        raw = str(p.get(k, "")).strip().replace(",", ".")
        try:
            val = float(raw)
            if not np.isfinite(val): raise ValueError
        except ValueError:
            errs.append(f"{labels[k]}: “{raw}” is not a valid number"); continue
        if kind is int and val != int(val): errs.append(f"{labels[k]}: must be a whole number"); continue
        val = kind(val)
        if val < 0: errs.append(f"{labels[k]}: must not be negative"); continue
        if k in ("BounceRates", "ExitRates") and val > 1: errs.append(f"{labels[k]}: must be between 0 and 1"); continue
        row[k] = val
        hi = meta["numeric_ranges"].get(k, [None, None])[1]
        if hi is not None and val > hi: warns.append(f"{labels[k]} = {val:g} is above the largest value in the training data ({hi:g}); the model is extrapolating.")
    if not errs:
        for pg, du in [("Administrative", "Administrative_Duration"), ("Informational", "Informational_Duration"), ("ProductRelated", "ProductRelated_Duration")]:
            if row[pg] == 0 and row[du] > 0: errs.append(f"{labels[du]} is above 0 although {labels[pg]} is 0 (never occurs in the data)")
    if not errs:
        if row["Administrative"] + row["Informational"] + row["ProductRelated"] == 0: warns.append("No page views at all: such sessions are very rare in the training data (5 of 9,764).")
        if row["BounceRates"] > row["ExitRates"]: warns.append("BounceRates is larger than ExitRates: inconsistent for a single page, but it occurs in about 1 % of the training data.")
    for k in ("Month", "VisitorType", "TrafficType", "OperatingSystems", "Browser", "Region"):
        v = str(p.get(k, ""))
        if v not in meta["categorical_levels"][k]: errs.append(f"{k}: choose a value from the list")
        row[k] = v
    try: sd = float(p.get("SpecialDay", "")); assert sd in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    except Exception: errs.append("SpecialDay: choose a value from the list"); sd = 0.0
    row["SpecialDay"] = sd; row["Weekend"] = 1 if str(p.get("Weekend", "0")).lower() in ("1", "true", "on", "yes") else 0
    return row, errs, warns


def score(row):
    meta = STATE["meta"]
    df = pd.DataFrame([{**{c: 0 for c in meta["input_columns"]}, **row, "PageValues": 0.0}])[meta["input_columns"]]    # PageValues is dropped by the E2 pipeline
    return float(get_model().predict_proba(df)[0, 1])


@app.post("/api/predict")
def api_predict():
    p = request.get_json(silent=True) or {}
    row, errs, warns = validate(p)
    if errs: return jsonify(ok=False, errors=errs), 400
    try: s = score(row)
    except Exception as e: return jsonify(ok=False, errors=[f"The model could not score this input: {e}"]), 500
    T = STATE["T"]
    return jsonify(ok=True, score=round(s, 4), threshold=THRESHOLD, flagged=bool(s >= THRESHOLD), warnings=warns,
                   context=dict(precision=T["precision"], recall=T["recall"], base_rate=T["positive_rate"]),
                   from_training_example=bool(p.get("_example")))


@app.get("/api/example")
def api_example():
    label = 1 if request.args.get("label") == "1" else 0
    import step5_models as sm
    X, y = sm.load_train_raw()                                   # TRAINING rows only
    r = X.iloc[int(np.random.RandomState(7).choice(np.where(y.values == label)[0]))]
    vals = {k: (str(r[k]) if k in STATE["meta"]["categorical_levels"] else (int(r[k]) if k == "Weekend" else round(float(r[k]), 4))) for k in STATE["meta"]["input_columns"] if k != "PageValues"}
    vals["SpecialDay"] = f"{float(r['SpecialDay']):.1f}"
    return jsonify(values=vals, actual="purchase" if label else "no purchase")


# ---------------- self-test ----------------
def selftest():
    log = []; test_log = ROOT / "data/test_set_access_log.txt"; before = test_log.read_text() if test_log.exists() else None

    def ok(c, msg): log.append(("PASS" if c else "FAIL", msg)); assert c, msg
    c = app.test_client(); r = c.get("/"); html = r.get_data(as_text=True)
    ok(r.status_code == 200, "home page renders")
    for sec in ["overview", "requirements", "eda", "features", "model", "comparison", "scenarios", "final", "predict", "limits"]: ok(f'id="{sec}"' in html, f"section present: {sec}")
    for k, v in [("tn", "1,488"), ("fp", "571"), ("fn", "125"), ("tp", "257")]: ok(v in html, f"confusion cell {k} = {v} shown")
    for v in ["0.373", "0.786", "0.425", "0.310", "0.673"]: ok(v in html, f"final test value {v} shown")
    ok(all("calibrated" in html for _ in [0]), "calibration warning present"); ok("not been validated" in html or "not validated" in html, "real-time limitation present")
    for f in ["class_dist", "cv_E2", "cv_R", "cv_E4", "scenarios", "importance", "test_curves", "test_confusion", "cv_vs_test"]: ok(c.get(f"/static/charts/{f}.png").status_code == 200, f"chart served: {f}")
    for e in EDA: ok(c.get(f"/figures/{e[0]}").status_code == 200, f"EDA figure served: {e[0]}")
    ok(c.get("/figures/../../models/final_model_meta.json").status_code in (404, 400), "figure route rejects other files")
    base = dict(Administrative=0, Informational=0, ProductRelated=20, Administrative_Duration=0, Informational_Duration=0, ProductRelated_Duration=600, BounceRates=0.02, ExitRates=0.04,
                SpecialDay="0.0", Month="Nov", VisitorType="Returning_Visitor", Weekend=0, OperatingSystems="2", Browser="2", Region="1", TrafficType="2")
    r = c.post("/api/predict", json=base); j = r.get_json(); ok(r.status_code == 200 and j["ok"] and 0 <= j["score"] <= 1, f"valid prediction score {j.get('score')}")
    ex = {lab: c.get(f"/api/example?label={lab}").get_json() for lab in (0, 1)}
    sc = {}
    for lab, e in ex.items(): sc[lab] = c.post("/api/predict", json=e["values"]).get_json()["score"]
    ok(0 <= sc[0] <= 1 and 0 <= sc[1] <= 1, f"example sessions score ({sc[0]:.3f}, {sc[1]:.3f})")
    for name, patch, frag in [("text", dict(ExitRates="abc"), "not a valid number"), ("rate>1", dict(ExitRates="1.5"), "between 0 and 1"), ("negative", dict(ProductRelated=-3), "negative"),
                              ("fraction", dict(ProductRelated=2.5), "whole number"), ("time without pages", dict(ProductRelated=0), "never occurs"), ("bad month", dict(Month="Jan"), "choose a value"),
                              ("empty", dict(BounceRates=""), "not a valid number"), ("nan", dict(BounceRates="nan"), "not a valid number")]:
        r = c.post("/api/predict", json={**base, **patch}); ok(r.status_code == 400 and frag in " ".join(r.get_json()["errors"]), f"invalid input rejected: {name}")
    r = c.post("/api/predict", json={**base, "ProductRelated": 5000}); ok(r.status_code == 200 and r.get_json()["warnings"], "out-of-range value gives a warning")
    ok(c.post("/api/predict", data="not json").status_code == 400, "non-JSON request rejected without crash")
    T = STATE["T"]; ok((T["tn"], T["fp"], T["fn"], T["tp"]) == (1488, 571, 125, 257) and round(T["average_precision"], 3) == 0.373, "saved test results equal the Stage 7 values")
    after = test_log.read_text() if test_log.exists() else None; ok(before == after == "RandomForest", "test-access log unchanged (single Stage 7 access)")
    (ROOT / "presentation").mkdir(exist_ok=True); (ROOT / "presentation/dashboard_flask_selftest.txt").write_text("\n".join(f"{a}: {b}" for a, b in log))
    print("\n".join(f"{a}: {b}" for a, b in log)); print("SELFTEST OK")


if __name__ == "__main__":
    load_state()
    if "--selftest" in sys.argv: selftest(); sys.exit(0)
    url = "http://127.0.0.1:5000"
    if "--no-browser" not in sys.argv: threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"Dashboard running at {url}  (Ctrl+C to stop)")
    app.run(host="127.0.0.1", port=5000, debug=False)
