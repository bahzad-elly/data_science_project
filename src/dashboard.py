"""
Stages 8-9: simple Tkinter dashboard for the Online Shoppers purchase-intention project.

    python src/dashboard.py                 # open the dashboard
    python src/dashboard.py --selftest      # build every tab, run example + invalid predictions, save screenshots, exit

Everything shown is read from saved project outputs (nothing is re-trained, nothing is re-evaluated):
  data/stage7/*            validation (cross-validation) tables, final test results and test predictions
  data/shoppers_clean.csv, figures/*.png      Stage 3 / 4 outputs
  models/final_random_forest.joblib, models/final_model_meta.json, models/final_model_feature_importance.csv
The prediction tab loads the frozen final Random Forest (scenario E2, threshold 0.45). The test set is never opened here.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import tkinter as tk
from tkinter import ttk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from PIL import Image, ImageTk
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))                       # the pickled pipeline refers to step5_models / feature_pool
S7 = ROOT / "data/stage7"; FIG = ROOT / "figures"; MOD = ROOT / "models"
BLUE, GREY, DARK = "#4472A8", "#9AA3AE", "#1F3B5C"
MODELS = ["LogisticRegression", "DecisionTree", "RandomForest", "CatBoost"]
SHORT = {"LogisticRegression": "Logistic\nRegression", "DecisionTree": "Decision\nTree", "RandomForest": "Random\nForest", "CatBoost": "CatBoost"}
SCEN = {"E2 - without PageValues (PRIMARY)": "E2", "R - with PageValues (secondary)": "R", "E4 - without PageValues, ExitRates, BounceRates (supplementary)": "E4"}
THRESHOLD = 0.45

EDA = {
    "Target distribution (01_target.png)": ("01_target.png", "Share of sessions that ended in a purchase (Revenue = 1) in the cleaned data set: about 15.6 %. The classes are imbalanced, so accuracy alone would be misleading; Average Precision, F1, precision and recall are used."),
    "Purchase rate by month (02_month.png)": ("02_month.png", "Share of purchasing sessions per month. Only 10 months occur in the data (no January or April). Descriptive only: the monthly rates come from one year and do not show causes."),
    "Purchase rate by visitor type (03_visitor.png)": ("03_visitor.png", "Share of purchasing sessions for new, returning and other visitors."),
    "Correlation matrix (04_corr.png)": ("04_corr.png", "Pearson correlations between the numeric raw features and Revenue (last row). PageValues has by far the strongest link with Revenue (0.5), which is why its availability at prediction time was investigated (see Limitations). BounceRates/ExitRates and ProductRelated/its duration are strongly correlated with each other (0.9)."),
    "Features by class (05_boxplots.png)": ("05_boxplots.png", "Box-plots of PageValues, ProductRelated_Duration and ExitRates for non-buyers (0) and buyers (1): buyers have higher PageValues and lower ExitRates; all three are strongly right-skewed with many outliers, which were kept."),
    "Stage 4 feature ranking (06_feature_importance.png)": ("06_feature_importance.png", "Stage 4 ranking on the training portion WITH PageValues in the pool (Random Forest importance and mutual information). It is not the ranking of the final model; the final model excludes PageValues (see the Features tab)."),
}
EDA_NOTE = ("These figures are descriptive statistics of the whole cleaned data set (12,205 sessions). Stage 3 computed label-conditional "
            "statistics (purchase rate by month and visitor type, correlation with Revenue, box-plots by class) on ALL rows, including rows later "
            "placed in the test set. No cleaning rule or feature definition was derived from them, but the test set is therefore not completely "
            "label-blind (documented limitation).")


def load_json(p): return json.loads(Path(p).read_text())


class Dashboard(ttk.Frame):
    def __init__(self, root):
        super().__init__(root)
        self.root = root; self.pack(fill="both", expand=True)
        self.test = load_json(S7 / "test_results.json"); self.meta = load_json(MOD / "final_model_meta.json")
        self.cmp = {s: pd.read_csv(S7 / f"comparison_{s}.csv").set_index("model") for s in ["E2", "R", "E4"]}
        self.cm = {s: pd.read_csv(S7 / f"confusion_matrix_pooled_{s}.csv").set_index("model") for s in ["E2", "R", "E4"]}
        self.model = None; self._imgs = []; self._canvases = []
        nb = ttk.Notebook(self); nb.pack(fill="both", expand=True, padx=6, pady=6); self.nb = nb
        self.tabs = {}
        for name, fn in [("Overview", self.tab_overview), ("Data & EDA", self.tab_eda), ("Features", self.tab_features),
                         ("Model comparison (CV)", self.tab_compare), ("E2 / R / E4", self.tab_scenarios),
                         ("Final test result", self.tab_test), ("Predict", self.tab_predict), ("Limitations", self.tab_limits)]:
            f = ttk.Frame(nb); nb.add(f, text=name); self.tabs[name] = f; fn(f)

    # ---------- helpers ----------
    def heading(self, parent, text, size=13):
        ttk.Label(parent, text=text, font=("Segoe UI", size, "bold")).pack(anchor="w", padx=10, pady=(8, 2))

    def para(self, parent, text, wrap=1230, bold=False, pady=2, side="top"):
        l = ttk.Label(parent, text=text, wraplength=wrap, justify="left", font=("Segoe UI", 9, "bold" if bold else "normal"))
        l.pack(anchor="w", padx=10, pady=pady, side=side); return l

    def fig(self, parent, figsize, side="top", fill="both", expand=True):
        f = Figure(figsize=figsize, dpi=100); c = FigureCanvasTkAgg(f, master=parent)
        c.get_tk_widget().pack(side=side, fill=fill, expand=expand, padx=6, pady=2); self._canvases.append(c); return f, c

    def table(self, parent, df, height=5, widths=None):
        tv = ttk.Treeview(parent, columns=list(df.columns), show="headings", height=height)
        for i, c in enumerate(df.columns):
            tv.heading(c, text=c); tv.column(c, width=(widths or {}).get(c, 110), anchor="center" if i else "w")
        for _, r in df.iterrows(): tv.insert("", "end", values=list(r))
        tv.pack(anchor="w", padx=10, pady=4); return tv

    # ---------- 1. overview ----------
    def tab_overview(self, f):
        self.heading(f, "Predicting online shoppers' purchase intention", 16)
        self.para(f, "Binary classification: does an online-shopping session end in a purchase (Revenue = 1)?  Final model: Random Forest, "
                     "scenario E2 (PageValues excluded).", bold=True)
        self.para(f, "Problem: shops want to understand which browsing behaviour goes with buying. The target is imbalanced (about 15.6 % buyers). "
                     "Data: UCI 'Online Shoppers Purchasing Intention' data set, 12,330 sessions x 18 columns; 125 exact duplicates removed -> 12,205 sessions. "
                     "Split: 9,764 training sessions (cross-validation, tuning, selection) and 2,441 held-out test sessions (opened once).")
        self.para(f, "Scenarios: E2 = PageValues family removed (PRIMARY, because PageValues availability at prediction time is unresolved); "
                     "R = with PageValues (secondary, only valid if PageValues is available); E4 = without PageValues, ExitRates and BounceRates (supplementary).")
        t = self.test
        self.para(f, f"Final test result (single evaluation, {t['n_test']:,} sessions, threshold {t['threshold']}): Average Precision {t['average_precision']:.3f}, "
                     f"ROC-AUC {t['roc_auc']:.3f}, F1 {t['f1']:.3f}, precision {t['precision']:.3f}, recall {t['recall']:.3f}.", bold=True)
        self.para(f, "Cross-validation results (Model comparison tab) were used to choose the model; the test result is the only final estimate. "
                     "Model scores are not calibrated probabilities. The model was built from completed-session summaries and is NOT validated for real-time prediction.")
        clean = pd.read_csv(ROOT / "data/shoppers_clean.csv"); vc = clean.Revenue.value_counts().sort_index()
        row = ttk.Frame(f); row.pack(anchor="w", fill="x", pady=6)
        fg, _ = self.fig(row, (5.6, 3.0), side="left", fill="none", expand=False); ax = fg.add_subplot(111)
        b = ax.bar(["No purchase (0)", "Purchase (1)"], vc.values, color=[GREY, BLUE])
        for r, v in zip(b, vc.values): ax.text(r.get_x() + r.get_width() / 2, v, f"{v:,}\n({v / vc.sum():.1%})", ha="center", va="bottom", fontsize=8)
        ax.set(title="Class distribution of the cleaned data (12,205 sessions)", ylabel="Number of sessions", ylim=(0, vc.max() * 1.25)); fg.tight_layout()
        ttk.Label(f, text="Chart: the target is imbalanced (about 1 buyer in 6.4 sessions).\nWhole cleaned data set (train + test rows),\ndescriptive only.", justify="left").pack(side="left", padx=10, anchor="n", pady=30)

    # ---------- 2. EDA ----------
    def tab_eda(self, f):
        self.heading(f, "Data cleaning and exploratory analysis (Stage 3 / 4 saved figures)")
        self.para(f, "Cleaning: 12,330 rows, no missing values; 125 exact duplicate rows removed; 'June' normalised to 'Jun'; extreme but plausible durations kept; "
                     "no row was dropped for outliers.")
        self.eda_var = tk.StringVar(value=list(EDA)[0])
        cb = ttk.Combobox(f, textvariable=self.eda_var, values=list(EDA), state="readonly", width=60); cb.pack(anchor="w", padx=10, pady=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self.show_eda())
        self.eda_img = ttk.Label(f); self.eda_img.pack(pady=2)
        self.eda_cap = self.para(f, ""); self.para(f, EDA_NOTE)
        self.show_eda()

    def show_eda(self):
        fn, cap = EDA[self.eda_var.get()]
        im = Image.open(FIG / fn); im.thumbnail((760, 360)); ph = ImageTk.PhotoImage(im); self._imgs.append(ph)
        self.eda_img.configure(image=ph); self.eda_cap.configure(text=cap)

    # ---------- 3. features ----------
    def tab_features(self, f):
        self.heading(f, "Features used by the final model (scenario E2)")
        self.para(f, "Caution: impurity importance is computed on the training data, favours features with many distinct values and does not prove cause and effect. "
                     "ExitRates, BounceRates and BounceExitGap rank high; their availability at prediction time is uncertain (supplementary scenario E4 drops them).", side="bottom")
        self.para(f, f"The model uses {self.meta['n_selected']} features chosen inside the training pipeline (correlation filter, mutual information + Random Forest "
                     "importance) plus 6 categorical columns, with PageValues removed beforehand. Pages visited, time on product pages, ExitRates/BounceRates, "
                     "visitor type and season/month carry the signal.", side="bottom")
        imp = pd.read_csv(MOD / "final_model_feature_importance.csv", index_col=0).importance.head(12)[::-1]
        fg, _ = self.fig(f, (8.4, 3.9)); ax = fg.add_subplot(111)
        ax.barh([i.replace("nominal:", "") for i in imp.index], imp.values, color=BLUE)
        ax.set(title="Final Random Forest: top 12 features by impurity-based importance", xlabel="Mean decrease in impurity (sums to 1 over all features)"); ax.grid(axis="x", alpha=.3); fg.tight_layout()

    # ---------- 4. model comparison ----------
    def tab_compare(self, f):
        self.heading(f, "Model comparison - 5-fold nested cross-validation on the training portion (NOT the test set)")
        self.cmp_var = tk.StringVar(value=list(SCEN)[0])
        cb = ttk.Combobox(f, textvariable=self.cmp_var, values=list(SCEN), state="readonly", width=70); cb.pack(anchor="w", padx=10)
        cb.bind("<<ComboboxSelected>>", lambda e: self.draw_compare())
        self.para(f, "Bars = mean over 5 identical outer folds; whiskers = standard deviation across folds. Average Precision (area under the precision-recall curve; "
                     "chance level = 0.156) was the primary metric; ROC-AUC measures ranking over all thresholds; precision, recall and F1 use the threshold chosen "
                     "from inner cross-validation. Random Forest and CatBoost are practically tied; Random Forest was chosen for lower tuning cost and stable settings, "
                     "not for a meaningful accuracy advantage.", side="bottom")
        self.cmp_tab = ttk.Frame(f); self.cmp_tab.pack(fill="x", side="bottom")
        self.cmp_fig, self.cmp_canvas = self.fig(f, (10.4, 3.6))
        self.draw_compare()

    def draw_compare(self):
        s = SCEN[self.cmp_var.get()]; d = self.cmp[s].loc[MODELS]; fg = self.cmp_fig; fg.clear()
        ax1, ax2, ax3 = fg.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1, 1.7]})
        cols = [DARK if m == "RandomForest" else BLUE for m in MODELS]
        for ax, met, ttl, yl in [(ax1, "average_precision", "Average Precision", "Average Precision (0-1)"), (ax2, "roc_auc", "ROC-AUC", "ROC-AUC (0.5 = chance)")]:
            ax.bar(range(4), d[f"{met}_mean"], yerr=d[f"{met}_std"], color=cols, capsize=3); ax.set_xticks(range(4)); ax.set_xticklabels([SHORT[m] for m in MODELS], fontsize=7)
            ax.set(title=ttl, ylabel=yl); ax.set_ylim(0, 1)
            for i, v in enumerate(d[f"{met}_mean"]): ax.text(i, v + 0.03, f"{v:.3f}", ha="center", fontsize=7)
        w = 0.25
        for j, (met, lab, c) in enumerate([("precision", "Precision", GREY), ("recall", "Recall", BLUE), ("f1", "F1", DARK)]):
            ax3.bar(np.arange(4) + (j - 1) * w, d[f"{met}_mean"], w, yerr=d[f"{met}_std"], label=lab, color=c, capsize=2)
        ax3.set_xticks(range(4)); ax3.set_xticklabels([SHORT[m] for m in MODELS], fontsize=7); ax3.set(title="Precision, Recall, F1 (tuned threshold)", ylabel="Score (0-1)", ylim=(0, 1)); ax3.legend(fontsize=7)
        fg.tight_layout(); self.cmp_canvas.draw()
        for w_ in self.cmp_tab.winfo_children(): w_.destroy()
        t = pd.DataFrame({"Model": MODELS, **{n: [f"{d.loc[m, k + '_mean']:.3f} +/- {d.loc[m, k + '_std']:.3f}" for m in MODELS]
                          for n, k in [("Avg Precision", "average_precision"), ("ROC-AUC", "roc_auc"), ("F1", "f1"), ("Precision", "precision"), ("Recall", "recall")]}})
        self.table(self.cmp_tab, t, height=4, widths={"Model": 140, "Avg Precision": 120, "ROC-AUC": 120, "F1": 120, "Precision": 120, "Recall": 120})

    # ---------- 5. scenarios ----------
    def tab_scenarios(self, f):
        self.heading(f, "Scenario comparison: E2 (primary) vs R (with PageValues) vs E4 (also without ExitRates/BounceRates)")
        self.para(f, "All values: 5-fold cross-validation on the training portion. The test set was evaluated only for the final model in E2.", side="bottom")
        self.para(f, "Removing PageValues lowers Average Precision from about 0.75 to about 0.38 for the best models (ROC-AUC 0.93 -> 0.78); also removing ExitRates and BounceRates "
                     "costs only about 0.02 more. The model ordering does not change: Random Forest and CatBoost form one tier, Logistic Regression and Decision Tree a lower tier. "
                     "Whether PageValues exists when a prediction is needed cannot be shown from the data, so R numbers must not be presented as real-world performance.", side="bottom")
        fg, _ = self.fig(f, (10.4, 3.9)); ax1, ax2 = fg.subplots(1, 2); w = 0.26
        for ax, met, yl in [(ax1, "average_precision", "Average Precision (cross-validation mean)"), (ax2, "roc_auc", "ROC-AUC (cross-validation mean)")]:
            for j, (s, c, lab) in enumerate([("E2", DARK, "E2 primary"), ("R", GREY, "R with PageValues"), ("E4", BLUE, "E4 supplementary")]):
                d = self.cmp[s].loc[MODELS]; ax.bar(np.arange(4) + (j - 1) * w, d[f"{met}_mean"], w, yerr=d[f"{met}_std"], label=lab, color=c, capsize=2)
            ax.set_xticks(range(4)); ax.set_xticklabels([SHORT[m] for m in MODELS], fontsize=8); ax.set(ylabel=yl, ylim=(0, 1), title=met.replace("_", " ").title()); ax.legend(fontsize=7)
        fg.tight_layout()

    # ---------- 6. final test ----------
    def tab_test(self, f):
        t = self.test
        self.heading(f, "FINAL TEST RESULT - Random Forest, scenario E2 (single evaluation on the untouched 20 % test set)")
        self.para(f, f"Reading: of {t['tp'] + t['fn']} real buyers, {t['tp']} were found (recall {t['recall']:.2f}); of {t['tp'] + t['fp']} sessions flagged, {t['tp']} bought "
                     f"(precision {t['precision']:.2f}), i.e. about {t['fp'] / t['tp']:.1f} false alarms per true buyer. Performance is modest and close to the cross-validation estimate "
                     "(no sign of overfitting to the validation folds). The intervals describe test-sample noise only. PageValues is not used by this model.", side="bottom")
        top = ttk.Frame(f); top.pack(fill="x")
        rows = []
        cv = self.cmp["E2"].loc["RandomForest"]
        for n, k, ci in [("Average Precision", "average_precision", "average_precision_ci95"), ("ROC-AUC", "roc_auc", "roc_auc_ci95"), ("F1", "f1", "f1_ci95"),
                         ("Precision", "precision", "precision_ci95"), ("Recall", "recall", "recall_ci95")]:
            rows.append([n, f"{t[k]:.3f}", f"{t[ci][0]:.3f} - {t[ci][1]:.3f}", f"{cv[k + '_mean']:.3f} +/- {cv[k + '_std']:.3f}"])
        rows.append(["Balanced accuracy", f"{t['balanced_accuracy']:.3f}", "-", f"{cv['balanced_accuracy_mean']:.3f} +/- {cv['balanced_accuracy_std']:.3f}"])
        self.table(top, pd.DataFrame(rows, columns=["Metric", "TEST value", "95 % bootstrap interval", "Cross-validation (E2, mean +/- sd)"]), height=6,
                   widths={"Metric": 150, "TEST value": 90, "95 % bootstrap interval": 190, "Cross-validation (E2, mean +/- sd)": 260})
        p = pd.read_csv(S7 / "test_predictions.csv")
        fg, _ = self.fig(f, (10.6, 3.3)); a1, a2, a3 = fg.subplots(1, 3)
        pr, rc, _ = precision_recall_curve(p.y, p.proba); a1.plot(rc, pr, color=BLUE); a1.axhline(p.y.mean(), ls=":", c=GREY)
        a1.set(title=f"Precision-Recall (test), AP = {t['average_precision']:.3f}", xlabel="Recall (share of buyers found)", ylabel="Precision (share of flagged who buy)"); a1.text(0.5, p.y.mean() + 0.02, "chance = 0.156", fontsize=7, color="dimgray")
        fpr, tpr, _ = roc_curve(p.y, p.proba); a2.plot(fpr, tpr, color=BLUE); a2.plot([0, 1], [0, 1], ls=":", c=GREY)
        a2.set(title=f"ROC (test), AUC = {t['roc_auc']:.3f}", xlabel="False positive rate", ylabel="True positive rate (recall)")
        cm = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]]); a3.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2): a3.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > 900 else "black", fontsize=11)
        a3.set(title=f"Confusion (test, thr. {t['threshold']})", xticks=[0, 1], yticks=[0, 1], xticklabels=["Predicted\nno purchase", "Predicted\npurchase"], yticklabels=["Actual\nno purchase", "Actual\npurchase"])
        for a in (a1, a2): a.grid(alpha=.3)
        fg.tight_layout()

    # ---------- 7. predict ----------
    def tab_predict(self, f):
        self.heading(f, "Predict one completed session with the final Random Forest")
        self.para(f, "Enter a COMPLETED session's summary (whole-session totals, as in the training data). The model has not been validated for predicting during an ongoing "
                     "session. The result is a model SCORE between 0 and 1, not a calibrated probability of purchase. PageValues is not an input (the final model excludes it).")
        m = self.meta; lv = m["categorical_levels"]; self.vars = {}; self.entries = {}; self.example_note = None
        grid = ttk.Frame(f); grid.pack(anchor="w", padx=10, pady=4)
        num = [("Administrative", "Administrative pages viewed (count)", "0"), ("Administrative_Duration", "Time on administrative pages (seconds)", "0"),
               ("Informational", "Informational pages viewed (count)", "0"), ("Informational_Duration", "Time on informational pages (seconds)", "0"),
               ("ProductRelated", "Product-related pages viewed (count)", "20"), ("ProductRelated_Duration", "Time on product pages (seconds)", "600"),
               ("BounceRates", "BounceRates (0 to 1)", "0.02"), ("ExitRates", "ExitRates (0 to 1)", "0.04")]
        for i, (k, lab, d) in enumerate(num):
            r, c = divmod(i, 2); ttk.Label(grid, text=lab).grid(row=r, column=c * 2, sticky="w", padx=(0, 6), pady=2)
            v = tk.StringVar(value=d); e = ttk.Entry(grid, textvariable=v, width=12); e.grid(row=r, column=c * 2 + 1, sticky="w", padx=(0, 24)); self.vars[k] = v
        cats = [("Month", "Month", lv["Month"], "Nov"), ("VisitorType", "Visitor type", lv["VisitorType"], "Returning_Visitor"), ("SpecialDay", "Closeness to a special day", ["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"], "0.0"),
                ("TrafficType", "Traffic type (code)", lv["TrafficType"], "2"), ("OperatingSystems", "Operating system (code)", lv["OperatingSystems"], "2"),
                ("Browser", "Browser (code)", lv["Browser"], "2"), ("Region", "Region (code)", lv["Region"], "1")]
        for i, (k, lab, vals, d) in enumerate(cats):
            r, c = divmod(i, 2); r += 4; ttk.Label(grid, text=lab).grid(row=r, column=c * 2, sticky="w", pady=2)
            v = tk.StringVar(value=d); cb = ttk.Combobox(grid, textvariable=v, values=vals, state="readonly", width=18); cb.grid(row=r, column=c * 2 + 1, sticky="w", padx=(0, 24)); self.vars[k] = v
        self.vars["Weekend"] = tk.IntVar(value=0); ttk.Checkbutton(grid, text="Weekend", variable=self.vars["Weekend"]).grid(row=8, column=0, sticky="w", pady=2)
        for v in self.vars.values(): v.trace_add("write", lambda *a: setattr(self, "example_note", None))   # editing a field ends the 'training example' state
        bt = ttk.Frame(f); bt.pack(anchor="w", padx=10, pady=6)
        ttk.Button(bt, text="Predict", command=self.predict).pack(side="left"); ttk.Button(bt, text="Example: buyer from training data", command=lambda: self.load_example(1)).pack(side="left", padx=8)
        ttk.Button(bt, text="Example: non-buyer from training data", command=lambda: self.load_example(0)).pack(side="left")
        self.result = tk.Text(f, height=11, width=130, wrap="word", font=("Segoe UI", 10), relief="flat", bg=self.root.cget("bg")); self.result.pack(anchor="w", padx=10, pady=4)
        self.result.tag_configure("b", font=("Segoe UI", 10, "bold")); self.result.tag_configure("err", foreground="#B00020", font=("Segoe UI", 10, "bold"))
        self.result.insert("end", "Fill in the fields and press Predict.\n"); self.result.configure(state="disabled")

    def write(self, parts):
        self.result.configure(state="normal"); self.result.delete("1.0", "end")
        for txt, tag in parts: self.result.insert("end", txt, tag)
        self.result.configure(state="disabled")

    def load_example(self, label):
        try:
            import step5_models as sm
            X, y = sm.load_train_raw(); idx = np.random.RandomState(7).choice(np.where(y.values == label)[0]); r = X.iloc[idx]
            for k, v in self.vars.items():
                if k == "Weekend": v.set(int(r[k]))
                elif k == "SpecialDay": v.set(f"{float(r[k]):.1f}")
                elif k in self.meta["categorical_levels"] or k in ("Month", "VisitorType"): v.set(str(r[k]))
                else: v.set(f"{float(r[k]):g}")
            self.example_note = "purchase" if label else "no purchase"
            self.write([(f"Loaded a real TRAINING session (actual outcome: {'purchase' if label else 'no purchase'}). It was used to fit the model, so its score is optimistic; "
                         "use it only to see how the form works. Press Predict.\n", "")])
        except Exception as e:
            self.write([(f"Could not load an example: {e}\n", "err")])

    def validate(self):
        """Return (row dict, errors, warnings). Errors block the prediction."""
        errs, warns, row = [], [], {}
        ranges = self.meta["numeric_ranges"]
        for k, kind in [("Administrative", int), ("Informational", int), ("ProductRelated", int), ("Administrative_Duration", float), ("Informational_Duration", float),
                        ("ProductRelated_Duration", float), ("BounceRates", float), ("ExitRates", float)]:
            raw = self.vars[k].get().strip().replace(",", ".")
            try:
                val = float(raw)
                if not np.isfinite(val): raise ValueError
                if kind is int and val != int(val): errs.append(f"{k}: must be a whole number"); continue
                val = kind(val)
            except ValueError:
                errs.append(f"{k}: '{raw}' is not a valid number"); continue
            if val < 0: errs.append(f"{k}: must not be negative")
            elif k in ("BounceRates", "ExitRates") and val > 1: errs.append(f"{k}: must be between 0 and 1")
            else:
                row[k] = val
                lo, hi = ranges.get(k, [None, None])
                if hi is not None and val > hi: warns.append(f"{k} = {val:g} is above the largest value in the training data ({hi:g}): the model is extrapolating.")
        if not errs:
            for p, d in [("Administrative", "Administrative_Duration"), ("Informational", "Informational_Duration"), ("ProductRelated", "ProductRelated_Duration")]:
                if row[p] == 0 and row[d] > 0: errs.append(f"{d}: time is above 0 although {p} is 0 (never occurs in the data)")
        if not errs:
            if row["Administrative"] + row["Informational"] + row["ProductRelated"] == 0: warns.append("No page views at all: such sessions are very rare in the training data (5 of 9,764).")
            if row["BounceRates"] > row["ExitRates"]: warns.append("BounceRates > ExitRates: inconsistent for a single page, but it occurs in about 1 % of the training data.")
        for k in ("Month", "VisitorType", "TrafficType", "OperatingSystems", "Browser", "Region"):
            if self.vars[k].get() not in self.meta["categorical_levels"][k]: errs.append(f"{k}: choose a value from the list")
            row[k] = self.vars[k].get()
        try: row["SpecialDay"] = float(self.vars["SpecialDay"].get())
        except ValueError: errs.append("SpecialDay: choose a value from the list")
        row["Weekend"] = int(self.vars["Weekend"].get())
        return row, errs, warns

    def get_model(self):
        if self.model is None:
            import joblib; self.model = joblib.load(MOD / "final_random_forest.joblib")
        return self.model

    def score_row(self, row):
        df = pd.DataFrame([{**{c: 0 for c in self.meta["input_columns"]}, **row, "PageValues": 0.0}])[self.meta["input_columns"]]   # PageValues is dropped by the E2 pipeline
        return float(self.get_model().predict_proba(df)[0, 1])

    def predict(self):
        row, errs, warns = self.validate()
        if errs:
            self.write([("Please correct the input:\n", "err")] + [(f" - {e}\n", "") for e in errs]); return None
        try: s = self.score_row(row)
        except Exception as e:
            self.write([(f"The model could not score this input: {e}\n", "err")]); return None
        t = self.test; buy = s >= THRESHOLD
        parts = [(f"Model score: {s:.3f}   (scale 0-1; NOT a calibrated probability of purchase)\n", "b"),
                 (f"Decision at the frozen threshold {THRESHOLD}: {'PURCHASE LIKELY (score >= 0.45)' if buy else 'purchase not flagged (score < 0.45)'}\n", "b"),
                 (f"Context from the held-out test set: among sessions scoring >= {THRESHOLD}, {t['precision']:.0%} actually bought (precision) and {t['recall']:.0%} of all buyers scored above it (recall); "
                  f"the overall purchase rate is {t['positive_rate']:.1%}. A flagged session is therefore far from certain to buy.\n", "")]
        if self.example_note: parts.append((f"NOTE: these inputs are a real TRAINING session (actual outcome: {self.example_note}); the model has seen it, so its score is optimistic.\n", "b"))
        if warns: parts += [("Warnings:\n", "b")] + [(f" - {w}\n", "") for w in warns]
        parts.append(("Limits: trained on completed sessions only; not validated for live prediction; PageValues is not used; ExitRates/BounceRates availability at prediction time is uncertain.\n", ""))
        self.write(parts); return s

    # ---------- 8. limitations ----------
    def tab_limits(self, f):
        self.heading(f, "Limitations and honest reading of the results")
        items = [
            "PageValues: a Google Analytics page-level value built from purchases. Whether it is available at prediction time, and whether the session's own purchase is inside it, cannot be determined from the data -> unresolved. Hence E2 (without PageValues) is the primary scenario and R is only secondary.",
            "ExitRates and BounceRates are also Google Analytics page-level metrics with uncertain availability at prediction time. The final model uses them; E4 shows removing them costs about 0.02 Average Precision.",
            "The data are completed-session totals. Real-time prediction during a running session has NOT been validated.",
            "Random Forest scores are not calibrated probabilities (class weights distort them). Only ranking and the 0.45 threshold decision are meaningful.",
            "Random Forest and CatBoost perform practically the same (AP difference 0.006, within fold noise); Random Forest was chosen for lower tuning cost and stable settings.",
            "Stage 3 exploratory analysis computed label-conditional statistics (purchase rate by month and visitor type, correlation with Revenue, box-plots by class) on all rows, including rows later held out as the test set; "
            "no cleaning rule or feature was defined from them, but the test set was not completely label-blind.",
            "Absolute performance without PageValues is modest: test AP 0.373 vs base rate 0.156; about 2.2 false alarms per true buyer at threshold 0.45.",
            "One shop, about 10 months (no January/April); no time-based split; search budgets differed between models (RF 12/18, CatBoost 12/27 candidates).",
            "Cross-validation numbers were used to choose the model and are mildly optimistic; the single test evaluation is the final estimate.",
        ]
        for i in items: self.para(f, "-  " + i, pady=3)


def selftest(root, app):
    out = ROOT / "presentation/screenshots"; out.mkdir(parents=True, exist_ok=True); log = []
    from PIL import ImageGrab
    def ok(c, msg): log.append(("PASS" if c else "FAIL", msg)); assert c, msg
    root.update(); root.lift(); root.attributes("-topmost", True); root.update()
    for i, (name, tab) in enumerate(app.tabs.items()):
        app.nb.select(tab); root.update_idletasks(); root.update()
        x, y, w, h = root.winfo_rootx(), root.winfo_rooty(), root.winfo_width(), root.winfo_height()
        try: ImageGrab.grab(bbox=(x, y, x + w, y + h)).save(out / f"{i + 1:02d}_{name.split(' ')[0].lower().replace('&', 'and').replace('/', '')}.png")
        except Exception as e: log.append(("WARN", f"screenshot failed for {name}: {e}"))
        ok(True, f"tab renders: {name}")
    for s in SCEN:
        app.cmp_var.set(s); app.draw_compare(); root.update(); ok(True, f"comparison chart: {s}")
    for e in EDA:
        app.eda_var.set(e); app.show_eda(); root.update(); ok(True, f"EDA figure: {e}")
    # prediction tests
    app.nb.select(app.tabs["Predict"]); s0 = app.predict(); ok(s0 is not None and 0 <= s0 <= 1, f"default input scores {s0:.3f}")
    app.load_example(1); sb = app.predict(); root.update()
    try: x, y, w, h = root.winfo_rootx(), root.winfo_rooty(), root.winfo_width(), root.winfo_height(); ImageGrab.grab(bbox=(x, y, x + w, y + h)).save(out / "07b_predict_result.png")
    except Exception as e: log.append(("WARN", f"screenshot failed: {e}"))
    app.load_example(0); sn = app.predict(); ok(sb is not None and sn is not None, f"examples score ({sb:.3f}, {sn:.3f})")
    app.vars["ExitRates"].set("abc"); ok(app.predict() is None and "not a valid number" in app.result.get("1.0", "end"), "invalid text rejected")
    app.vars["ExitRates"].set("1.5"); ok(app.predict() is None and "between 0 and 1" in app.result.get("1.0", "end"), "rate > 1 rejected")
    app.vars["ExitRates"].set("0.04"); app.vars["ProductRelated"].set("-3"); ok(app.predict() is None and "negative" in app.result.get("1.0", "end"), "negative count rejected")
    app.vars["ProductRelated"].set("2.5"); ok(app.predict() is None and "whole number" in app.result.get("1.0", "end"), "fractional count rejected")
    app.vars["ProductRelated"].set("0"); app.vars["ProductRelated_Duration"].set("100"); ok(app.predict() is None and "never occurs" in app.result.get("1.0", "end"), "duration without pages rejected")
    app.vars["ProductRelated"].set("5000"); app.vars["ProductRelated_Duration"].set("600"); sx = app.predict(); ok(sx is not None and "extrapolating" in app.result.get("1.0", "end"), "out-of-range value warns")
    app.vars["ProductRelated"].set("20"); app.vars["Month"].set("Jan"); ok(app.predict() is None, "unknown month rejected")
    t = app.test; ok((t["tn"], t["fp"], t["fn"], t["tp"]) == (1488, 571, 125, 257), "test confusion matrix = 1488/571/125/257")
    ok(round(t["average_precision"], 3) == 0.373 and round(t["roc_auc"], 3) == 0.786 and round(t["f1"], 3) == 0.425 and round(t["precision"], 3) == 0.310 and round(t["recall"], 3) == 0.673, "displayed test metrics match Stage 7")
    (ROOT / "presentation").mkdir(exist_ok=True); (ROOT / "presentation/dashboard_selftest.txt").write_text("\n".join(f"{a}: {b}" for a, b in log))
    print("\n".join(f"{a}: {b}" for a, b in log)); print("SELFTEST OK")


def main():
    try:
        import ctypes; ctypes.windll.shcore.SetProcessDpiAwareness(1)      # sharp text, correct window size on scaled Windows displays
    except Exception: pass
    root = tk.Tk(); root.title("Online Shoppers Purchase Intention - Dashboard")
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight(); root.geometry(f"{min(1300, sw - 40)}x{min(930, sh - 90)}+20+10"); root.minsize(1000, 700)
    ttk.Style().theme_use("clam")
    app = Dashboard(root)
    if "--selftest" in sys.argv:
        def run():
            try: selftest(root, app)
            except Exception:
                import traceback; traceback.print_exc(); print("SELFTEST FAILED")
            finally: root.destroy()
        root.after(300, run)
    root.mainloop()


if __name__ == "__main__":
    main()
