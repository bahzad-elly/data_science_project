"""
Stage 5b - Fold-safe feature pool + in-fold feature selection (refactor of Stage 4 logic; step4_features.py is untouched).

PoolBuilder      : raw cleaned columns -> candidate feature pool. Label-free. Anything learned from data (top-5 TrafficType
                   levels) is learned in fit() from the rows it is given, i.e. the training subset only.
InFoldSelector   : the ONLY component that reads labels before the classifier. fit(X, y) sees only the rows it is given, so inside
                   any CV loop it is fitted on the corresponding training subset only. Same rules as Stage 4:
                   (i) |corr|>0.95 filter (labels not used) -> (ii) Mutual Information + RF importance (labels used)
                   -> (iii) top-20 by combined rank OR RF importance >= 0.01.
"""
import hashlib
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier

SEED = 42
NOMINAL = ["VisitorType", "Month", "TrafficType", "Region", "Browser", "OperatingSystems"]
PAGEVALUE_FAMILY = ["PageValues", "log_PageValues", "HasPageValue"]
# Fixed, data-independent category lists (so no test/validation row can change the pool's column set)
MONTHS = ["Aug", "Dec", "Feb", "Jul", "Jun", "Mar", "May", "Nov", "Oct", "Sep"]
VISITOR_TYPES = ["New_Visitor", "Other", "Returning_Visitor"]
SEASONS = ["Autumn", "Spring", "Summer", "Winter"]
SEASON_OF = {"Feb": "Winter", "Dec": "Winter", "Mar": "Spring", "May": "Spring", "Jun": "Summer",
             "Jul": "Summer", "Aug": "Summer", "Sep": "Autumn", "Oct": "Autumn", "Nov": "Autumn"}   # calendar rule, no labels
BINARY_NAMES = {"HasPageValue", "IsNov", "IsReturning", "IsNew", "NearSpecialDay", "Weekend"}
BINARY_PREFIXES = ("Season_", "Month_", "VisitorType_", "TrafficGroup_")
CORR_THRESHOLD, TOP_K, RF_MIN = 0.95, 20, 0.01
_EPS = 1e-9


def is_binary(col):
    return col in BINARY_NAMES or col.startswith(BINARY_PREFIXES)


class PoolBuilder(BaseEstimator, TransformerMixin):
    def __init__(self, include_nominal=True, use_pagevalues=True):
        self.include_nominal = include_nominal
        self.use_pagevalues = use_pagevalues

    def fit(self, X, y=None):
        vc = X["TrafficType"].astype(str).value_counts()
        top = [k for k, _ in sorted(vc.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]   # frequency only, no labels
        self.top_traffic_ = top
        self.fit_index_ = X.index.copy()
        return self

    def transform(self, X):
        d = X
        out = d[["Administrative", "Administrative_Duration", "Informational", "Informational_Duration", "ProductRelated",
                 "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues", "SpecialDay", "Weekend"]].copy()
        tp = d.Administrative + d.Informational + d.ProductRelated
        td = d.Administrative_Duration + d.Informational_Duration + d.ProductRelated_Duration
        out["TotalPages"] = tp
        out["TotalDuration"] = td
        out["AvgTimePerPage"] = td / (tp + _EPS)
        out["ProductPageShare"] = d.ProductRelated / (tp + _EPS)
        out["ProductTimeShare"] = d.ProductRelated_Duration / (td + _EPS)
        out["AvgProductTime"] = d.ProductRelated_Duration / (d.ProductRelated + _EPS)
        out["BounceExitGap"] = d.ExitRates - d.BounceRates
        out["HasPageValue"] = (d.PageValues > 0).astype(int)
        out["IsReturning"] = (d.VisitorType == "Returning_Visitor").astype(int)
        out["IsNew"] = (d.VisitorType == "New_Visitor").astype(int)
        out["NearSpecialDay"] = (d.SpecialDay > 0).astype(int)
        for c in ["ProductRelated_Duration", "Administrative_Duration", "Informational_Duration", "PageValues"]:
            out["log_" + c] = np.log1p(d[c])
        out["log_TotalDuration"] = np.log1p(td)
        out["IsNov"] = (d.Month == "Nov").astype(int)
        tt = d["TrafficType"].astype(str)
        tg = np.where(tt.isin(self.top_traffic_), "T" + tt, "T_other")
        levels = sorted(["T" + t for t in self.top_traffic_] + ["T_other"])
        cats = {"Month": MONTHS, "VisitorType": VISITOR_TYPES,
                "TrafficGroup": levels, "Season": SEASONS}
        vals = {"Month": d.Month, "VisitorType": d.VisitorType, "TrafficGroup": pd.Series(tg, index=d.index),
                "Season": d.Month.map(SEASON_OF)}
        for name, cat in cats.items():
            v = pd.Categorical(vals[name], categories=cat)
            assert not pd.isna(v).any(), f"unseen category in {name}"
            out = pd.concat([out, pd.get_dummies(pd.Series(v, index=d.index), prefix=name, dtype=int)], axis=1)
        if not self.use_pagevalues:                         # E2: removed BEFORE selection
            out = out.drop(columns=[c for c in PAGEVALUE_FAMILY if c in out.columns])
        if self.include_nominal:                            # always kept, never subject to selection
            for c in NOMINAL:
                out[c] = d[c].astype(str).values
        return out


def corr_filter(Xs, threshold=CORR_THRESHOLD):
    """Stage-4 rule: drop every column that has |corr| > threshold with an EARLIER column. Uses features only."""
    corr = Xs.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    return [c for c in upper.columns if (upper[c] > threshold).any()]


def combine_and_select(mi, rf, top_k=TOP_K, rf_min=RF_MIN):
    """Pure function (no data, no fitting): combined percentile rank, top_k union RF >= rf_min."""
    rank = pd.DataFrame({"MI": mi, "RF": rf})
    rank["score"] = rank.MI.rank(pct=True) * 0.5 + rank.RF.rank(pct=True) * 0.5
    rank = rank.sort_index().sort_values("score", ascending=False, kind="stable")   # ties broken by column name -> deterministic
    selected = sorted(set(rank.index[:top_k]) | set(rank.index[rank.RF >= rf_min]), key=lambda c: (-rank.score[c], c))
    return selected, rank


def default_mi(Xf, y):          # identical call to Stage 4
    return pd.Series(mutual_info_classif(Xf, y, random_state=SEED), index=Xf.columns)


def default_rf(Xf, y):          # identical settings to Stage 4
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=3,
                                random_state=SEED, n_jobs=-1).fit(Xf, y)
    return pd.Series(rf.feature_importances_, index=Xf.columns)


SELECTION_STATS = {"computed": 0, "cache_hits": 0}
_CACHE = {}


class InFoldSelector(BaseEstimator, TransformerMixin):
    """Fit on the rows it receives (training subset). Result depends only on (rows, labels, columns, scorers) so it is cached
    by content hash and shared by the four models; this changes speed only, never the result."""
    def __init__(self, mi_fn=None, rf_fn=None, corr_threshold=CORR_THRESHOLD, top_k=TOP_K, rf_min=RF_MIN):
        self.mi_fn, self.rf_fn = mi_fn, rf_fn
        self.corr_threshold, self.top_k, self.rf_min = corr_threshold, top_k, rf_min

    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index)
        assert y.notna().all(), "selector received missing labels (a held-out label was passed in)"
        y = y.astype(int)
        mi_fn, rf_fn = self.mi_fn or default_mi, self.rf_fn or default_rf
        nominal = [c for c in X.columns if c in NOMINAL]
        selectable = [c for c in X.columns if c not in NOMINAL]
        key = hashlib.sha1(repr((tuple(selectable), self.corr_threshold, self.top_k, self.rf_min,
                                 getattr(mi_fn, "__qualname__", id(mi_fn)), getattr(rf_fn, "__qualname__", id(rf_fn)))).encode()
                           + X.index.values.tobytes() + y.values.tobytes()).hexdigest()
        self.fit_index_ = X.index.copy()
        self.nominal_ = nominal
        if key in _CACHE:
            SELECTION_STATS["cache_hits"] += 1
            self.dropped_corr_, self.selected_, self.rank_ = _CACHE[key]
            return self
        Xs = X[selectable]
        self.dropped_corr_ = corr_filter(Xs, self.corr_threshold)
        Xf = Xs.drop(columns=self.dropped_corr_)
        self.selected_, self.rank_ = combine_and_select(mi_fn(Xf, y), rf_fn(Xf, y), self.top_k, self.rf_min)
        SELECTION_STATS["computed"] += 1
        _CACHE[key] = (self.dropped_corr_, self.selected_, self.rank_)
        return self

    def transform(self, X):
        return X[self.selected_ + self.nominal_]
