#!/usr/bin/env python3
"""MLNN diabetes workbook: raw audit, dedupe, two stratified cuts, random forest and XGBoost, figures, results_summary.json."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"  # single native thread everywhere

import json
import re
import warnings
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from openpyxl import load_workbook
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, log_loss, matthews_corrcoef, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SEED, DPI, CURVE_MAX = 709, 300, 50
HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
MISS = "Missing / Out-of-range"
INK, MID, LIGHT = "#222222", "#808080", "#d9d9d9"
COLS = ["pregnancies", "glucose", "blood_pressure", "skin_thickness", "insulin", "bmi", "pedigree", "age", "outcome"]
FEATURES = COLS[:8]
ZERO_AS_MISSING = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
FLAG_COLS = ["pregnancies", "glucose", "blood_pressure", "skin_thickness", "insulin", "bmi", "age"]
FLAG_NAMES = [c + "_isna" for c in FLAG_COLS]
CUTS = {"cut_78_22": 0.22, "cut_65_35": 0.35}
CUT_TITLE = {"cut_78_22": "78/22 cut", "cut_65_35": "65/35 cut"}
REPORTED_POSITIVE_RATE = 0.349
UNIFORM = {0: 1.0, 1: 1.0}  # both classes weigh the same, in both algorithms and both grids
MARKERS = {"?": "?", "n/a": "n/a", "na": "n/a", "null": "null", "none": "none", "missing": "missing", "-999": "-999"}
OUTCOME = {"positive": 1, "pos": 1, "yes": 1, "true": 1, "1": 1, "negative": 0, "neg": 0, "no": 0, "false": 0, "0": 0}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.8})


def rel(p):
    """Path shown in messages: always relative to the script folder."""
    try:
        return Path(os.path.relpath(p, HERE)).as_posix()
    except ValueError:
        return Path(p).name


# ---------------------------------------------------------------- data and raw audit
def parse_cell(v):
    """Return (float or NaN, kind, tag). kind is None, 'empty', 'marker' or 'recovered'."""
    if v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and not v.strip()):
        return np.nan, "empty", "empty"
    if isinstance(v, (int, float)):
        return (np.nan, "marker", "-999") if v == -999 else (float(v), None, None)
    s = v.strip()
    k = s.lower()
    if k in MARKERS:
        return np.nan, "marker", MARKERS[k]
    if k == "zero":
        return 0.0, "recovered", "word_zero"
    tags = []
    if len(s) > 1 and s[0] == s[-1] == '"':
        tags.append("quoted")
        s = s[1:-1].strip()
    m = re.fullmatch(r"(.+?)\s*(?:mg/dL|mmHg|kg/m2)", s)
    if m:
        tags.append("unit_suffix")
        s = m.group(1)
    if re.fullmatch(r"\d+,\d+", s):
        tags.append("decimal_comma")
        s = s.replace(",", ".")
    return float(s), "recovered", "+".join(tags or ["plain_text"])


def find_workbook():
    for d in (HERE / "data", HERE.parent / "data"):
        hits = sorted(p for p in d.glob("*MLNN_assignment_data*.xlsx") if not p.name.startswith("~$"))
        hits = hits or sorted(p for p in d.glob("*.xlsx") if not p.name.startswith("~$"))
        if hits:
            return hits[0]
    raise SystemExit(f"No workbook found in {rel(HERE / 'data')} or {rel(HERE.parent / 'data')}")


def nest(counter):
    out = {}
    for (a, b), n in sorted(counter.items()):
        out.setdefault(a, {})[b] = n
    return out


def audit_raw(raw):
    """Count real empties, normalized missing markers, recovered feature strings and outcome spellings separately."""
    empties = {c: 0 for c in COLS}
    markers, spellings, recovered = Counter(), Counter(), Counter()
    for c in FEATURES:
        for v in raw[c]:
            _, kind, tag = parse_cell(v)
            if kind == "empty":
                empties[c] += 1
            elif kind == "marker":
                markers[(tag, c)] += 1
                spellings[(tag, repr(v))] += 1
            elif kind == "recovered":
                recovered[(tag, c)] += 1
    text, numeric = Counter(), Counter()
    for v in raw["outcome"]:
        if v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and not v.strip()):
            empties["outcome"] += 1
        elif isinstance(v, str):
            text[repr(v)] += 1
        else:
            numeric[repr(v)] += 1
    cls = lambda r: OUTCOME[r.strip("'\"").strip().lower()]
    rows = lambda cnt: [{"raw": r, "count": n, "class": cls(r)} for r, n in sorted(cnt.items(), key=lambda t: (cls(t[0]), -t[1]))]
    return {"real_empties": empties,
            "normalized_missing_markers": {"total": sum(markers.values()), "by_marker_and_column": nest(markers),
                                           "raw_spellings_by_marker": nest(spellings)},
            "recovered_feature_strings": {"total": sum(recovered.values()), "by_type_and_column": nest(recovered)},
            "outcome": {"text_spellings": rows(text), "text_total": sum(text.values()),
                        "numeric_values": rows(numeric), "numeric_total": sum(numeric.values())}}


def print_audit(a):
    show = lambda cols: ", ".join(f"{c} {n}" for c, n in cols.items())
    print("Raw audit before dedupe")
    emp = {c: n for c, n in a["real_empties"].items() if n}
    print(f"  real empties: {sum(emp.values())}" + (f" ({show(emp)})" if emp else ""))
    m = a["normalized_missing_markers"]
    print(f"  normalized missing markers: {m['total']}")
    for t, cols in m["by_marker_and_column"].items():
        print(f"    {t}: {sum(cols.values())} ({show(cols)})")
    r = a["recovered_feature_strings"]
    print(f"  recovered feature strings: {r['total']}")
    for t, cols in r["by_type_and_column"].items():
        print(f"    {t}: {sum(cols.values())} ({show(cols)})")
    o = a["outcome"]
    print(f"  outcome text spellings: {o['text_total']}")
    for e in o["text_spellings"]:
        print(f"    {e['raw']}: {e['count']} -> class {e['class']}")
    print(f"  outcome native numeric values: {o['numeric_total']}")
    for e in o["numeric_values"]:
        print(f"    {e['raw']}: {e['count']} -> class {e['class']}")


def load(path):
    wb = load_workbook(path, read_only=True)
    ws = wb["Data"] if "Data" in wb.sheetnames else wb.worksheets[0]
    rows = [r[:9] for r in ws.iter_rows(min_row=3, values_only=True) if any(c is not None for c in r[:9])]
    raw = pd.DataFrame(rows, columns=COLS, dtype=object)
    raw["excel_row"] = raw.index + 3
    audit = audit_raw(raw)
    if audit["real_empties"]["outcome"]:
        raise SystemExit("The outcome column has empty cells")
    print_audit(audit)
    dup = raw.drop(columns="excel_row").duplicated()
    kept = raw[~dup].reset_index(drop=True)
    df = pd.DataFrame({c: [parse_cell(v)[0] for v in kept[c]] for c in FEATURES})
    df["outcome"] = kept["outcome"].map(lambda v: OUTCOME[str(v).strip().lower()]).astype(int)
    return df, kept["excel_row"], int(dup.sum()), len(raw), audit


# ---------------------------------------------------------------- pipeline
def mask_invalid(X):
    X = X.copy()
    for c in ZERO_AS_MISSING:
        X.loc[X[c] == 0, c] = np.nan
    X.loc[(X["age"] < 18) | (X["age"] > 100), "age"] = np.nan
    return X


class MaskAndFlag(BaseEstimator, TransformerMixin):
    """Stateless: mask invalid readings, then append isna flags taken before any imputation."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = mask_invalid(X[FEATURES])
        return pd.concat([X, X[FLAG_COLS].isna().astype(int).add_suffix("_isna")], axis=1)

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURES + FLAG_NAMES)


def make_pipeline(model=None):
    prep = ColumnTransformer(
        [("num", Pipeline([("impute", IterativeImputer(estimator=Ridge(alpha=1.0), random_state=SEED)),
                           ("scale", RobustScaler())]), FEATURES),
         ("flags", "passthrough", FLAG_NAMES)],
        verbose_feature_names_out=False).set_output(transform="pandas")
    steps = [("maskflag", MaskAndFlag()), ("prep", prep)] + ([("model", model)] if model is not None else [])
    return Pipeline(steps)


def cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


# ---------------------------------------------------------------- models and settings
def specs():
    rf = lambda: RandomForestClassifier(random_state=SEED, n_jobs=1, class_weight=dict(UNIFORM))
    xg = lambda: XGBClassifier(random_state=SEED, n_jobs=1, nthread=1, eval_metric="logloss", objective="binary:logistic",
                               scale_pos_weight=1.0, verbosity=0)
    return {
        "Random forest": (rf, {"model__n_estimators": [50, 100, 200], "model__max_depth": [None, 4, 8],
                               "model__min_samples_leaf": [1, 3, 5]}),
        "XGBoost": (xg, {"model__n_estimators": [50, 100, 200], "model__max_depth": [2, 3, 4],
                         "model__learning_rate": [0.03, 0.1]}),
    }


RF_KEYS = ["n_estimators", "criterion", "max_depth", "min_samples_split", "min_samples_leaf", "min_weight_fraction_leaf",
           "max_features", "max_leaf_nodes", "min_impurity_decrease", "max_samples", "bootstrap", "oob_score",
           "class_weight", "ccp_alpha", "warm_start", "n_jobs", "random_state"]
MEANINGS = [  # (setting, configured value, description). A None value is reported as the word unset.
    ("max_depth", None, "unset: no depth limit, trees grow until leaves are pure or smaller than min_samples_split"),
    ("max_leaf_nodes", None, "unset: no cap on the number of leaves per tree"),
    ("max_samples", None, "unset: every tree draws a bootstrap sample as large as the training set"),
    ("oob_score", False, "disabled: no out of bag score is computed"),
    ("ccp_alpha", 0.0, "unset: 0 means no cost complexity pruning"),
    ("min_impurity_decrease", 0.0, "unset: 0 means any split with a positive gain is allowed"),
    ("min_weight_fraction_leaf", 0.0, "unset: 0 means no minimum weight fraction per leaf"),
    ("warm_start", False, "disabled: every fit builds a fresh forest"),
    ("class_weight", UNIFORM, "uniform: both classes weigh 1.0, no frequency weighting and no resampling"),
    ("scale_pos_weight", 1, "uniform: the positive class weighs the same as the negative class"),
    ("early_stopping_rounds", None, "unset: early stopping is off, every boosting round is built"),
    ("gamma", 0, "unset: 0 means no minimum loss reduction is needed to split"),
    ("reg_alpha", 0, "unset: 0 means no L1 penalty on leaf weights"),
    ("max_delta_step", 0, "unset: 0 means no cap on the leaf output step"),
    ("max_leaves", 0, "unset: 0 means no cap on leaves, depth governs growth"),
    ("subsample", 1, "unset: every row is used by every tree"),
    ("colsample_bytree", 1, "unset: every column is used by every tree"),
    ("colsample_bylevel", 1, "unset: every column is used at every level"),
    ("colsample_bynode", 1, "unset: every column is used at every node"),
    ("eval_metric", ["logloss"], "explicit logarithmic loss"),
    ("nthread", 1, "single native thread"),
    ("n_jobs", 1, "single worker"),
    ("n_nearest_features", None, "unset: every other feature predicts each feature"),
    ("min_value", None, "unset: no lower clip on imputed values"),
    ("max_value", None, "unset: no upper clip on imputed values"),
    ("sample_posterior", False, "disabled: imputations use the Ridge point prediction"),
]


def setting(name, v, effective=None):
    """Concrete setting entry: the value (the word unset instead of null), a description, and the fitted effective value if known."""
    text = next((t for k, target, t in MEANINGS
                 if k == name and isinstance(v, bool) == isinstance(target, bool) and v == target), None)
    d = {"value": "unset" if v is None else v, "description": text or "active at the value shown"}
    if effective is not None:
        d["effective"] = effective
    return d


def num(x):
    try:
        f = float(x)
    except (TypeError, ValueError):
        return x
    return int(f) if re.fullmatch(r"-?\d+", str(x)) else f


def xgb_native(model):
    """Read the settings the booster actually runs with from its fitted native configuration."""
    c = json.loads(model.get_booster().save_config())["learner"]
    gb = c["gradient_booster"]
    tp, gp = gb.get("tree_train_param", {}), c.get("generic_param", {})
    pick = lambda *k: num(next((tp[i] for i in k if i in tp), None))
    return {"booster": gb.get("name"), "objective": c["objective"].get("name"),
            "scale_pos_weight": num(c["objective"].get("reg_loss_param", {}).get("scale_pos_weight")),
            "eval_metric": [m.get("name") for m in c.get("metrics", [])],
            "tree_method": gb.get("gbtree_train_param", {}).get("tree_method"), "device": gp.get("device"),
            "nthread": num(gp.get("nthread")), "n_estimators": model.get_booster().num_boosted_rounds(),
            "learning_rate": pick("learning_rate", "eta"), "max_depth": pick("max_depth"),
            "min_child_weight": pick("min_child_weight"), "gamma": pick("gamma", "min_split_loss"),
            "max_delta_step": pick("max_delta_step"), "max_leaves": pick("max_leaves"),
            "subsample": pick("subsample"), "colsample_bytree": pick("colsample_bytree"),
            "colsample_bylevel": pick("colsample_bylevel"), "colsample_bynode": pick("colsample_bynode"),
            "reg_lambda": pick("lambda", "reg_lambda"), "reg_alpha": pick("alpha", "reg_alpha"),
            "grow_policy": tp.get("grow_policy"), "early_stopping_rounds": model.get_params().get("early_stopping_rounds"),
            "random_state": model.get_params().get("random_state"), "n_jobs": model.get_params().get("n_jobs")}


def rf_settings(model, n_train):
    eff = {"max_depth": int(max(e.tree_.max_depth for e in model.estimators_)),
           "max_leaf_nodes": int(max(e.tree_.n_leaves for e in model.estimators_)),
           "max_samples": int(n_train), "max_features": int(model.estimators_[0].max_features_)}
    p = model.get_params()
    return {k: setting(k, p[k], eff.get(k)) for k in RF_KEYS}


def preprocessing_settings(pipe):
    imp = pipe.named_steps["prep"].named_transformers_["num"].named_steps["impute"]
    sc = pipe.named_steps["prep"].named_transformers_["num"].named_steps["scale"]
    return {
        "masking": {"zero_as_missing": ZERO_AS_MISSING, "age_valid_range": [18, 100], "flags": FLAG_NAMES},
        "imputer": {"estimator": "Ridge", "ridge_alpha": imp.estimator.alpha, "max_iter": imp.max_iter,
                    "iterations_run": int(imp.n_iter_), "tol": imp.tol, "initial_strategy": imp.initial_strategy,
                    "imputation_order": imp.imputation_order, "random_state": imp.random_state,
                    "n_nearest_features": setting("n_nearest_features", imp.n_nearest_features),
                    "min_value": setting("min_value", None if np.isneginf(imp.min_value) else imp.min_value),
                    "max_value": setting("max_value", None if np.isposinf(imp.max_value) else imp.max_value),
                    "sample_posterior": setting("sample_posterior", imp.sample_posterior)},
        "scaler": {"name": "RobustScaler", "with_centering": sc.with_centering, "with_scaling": sc.with_scaling,
                   "quantile_range": list(sc.quantile_range), "unit_variance": sc.unit_variance,
                   "fitted_on": "training rows of the fold only"}}


def scores(yt, p):
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(yt, pred, labels=[0, 1]).ravel())
    s = {"roc_auc": roc_auc_score(yt, p), "specificity": tn / (tn + fp), "accuracy": accuracy_score(yt, pred),
         "balanced_accuracy": balanced_accuracy_score(yt, pred), "precision": precision_score(yt, pred, zero_division=0),
         "recall": recall_score(yt, pred), "f1": f1_score(yt, pred), "average_precision": average_precision_score(yt, p),
         "matthews_corrcoef": matthews_corrcoef(yt, pred), "log_loss": log_loss(yt, p, labels=[0, 1])}
    return s, {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def concrete(v):
    return "unset" if v is None else v


def fit_one(cut, algo, tuned, factory, grid, Xtr, ytr, Xte, yte, folds):
    pipe = make_pipeline(factory())
    grid_info = {"searched": False, "description": "no search: library defaults with the fixed seed and uniform class weights"}
    if tuned:
        gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=folds, n_jobs=1, refit=True).fit(Xtr, ytr)
        pipe = gs.best_estimator_
        grid_info = {"searched": True, "scoring": "roc_auc",
                     "cv": f"StratifiedKFold(n_splits=5, shuffle=True, random_state={SEED}) on this cut's fit rows only, "
                           "shared validation rows excluded, fold rows listed under meta.cuts",
                     "n_jobs": 1, "candidates": len(gs.cv_results_["params"]),
                     "param_grid": {k.replace("model__", ""): [concrete(x) for x in v] for k, v in grid.items()},
                     "best_params": {k.replace("model__", ""): concrete(v) for k, v in gs.best_params_.items()},
                     "best_cv_roc_auc": gs.best_score_,
                     "note": "the word unset in a grid means no limit for that option"}
    else:
        pipe.fit(Xtr, ytr)
    model = pipe.named_steps["model"]
    p = pipe.predict_proba(Xte)[:, 1]
    s, conf = scores(yte, p)
    names = list(pipe.named_steps["prep"].get_feature_names_out())
    settings = ({k: setting(k, v) for k, v in xgb_native(model).items()} if algo == "XGBoost"
                else rf_settings(model, len(Xtr)))
    rec = {"cut": cut, "algorithm": algo, "tuning": "grid searched" if tuned else "untuned", "scores": s,
           "confusion": conf, "importance_type": "gain" if algo == "XGBoost" else "mean decrease in impurity",
           "importances": dict(zip(names, (float(v) for v in model.feature_importances_))),
           "settings": settings, "preprocessing": preprocessing_settings(pipe), "grid": grid_info}
    return rec, (p >= 0.5).astype(int)


# ---------------------------------------------------------------- figures
def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=DPI)
    plt.close(fig)


def pretty(s):
    return s.replace("_", " ").capitalize()


def fig_counts(neg, pos):
    n = neg + pos
    fig, ax = plt.subplots(figsize=(8, 3.4))
    bars = ax.barh(["Negative", "Positive"], [neg, pos], color=[MID, INK])
    ax.set_xlim(0, n * 1.5)
    ax.set_ylim(-0.6, 1.9)
    for b, v in zip(bars, [neg, pos]):
        ax.text(v + n * 0.012, b.get_y() + b.get_height() / 2, f"{v} ({v / n:.1%})", va="center")
    ax.axvline(neg, color=INK, ls="--", lw=1)
    ax.text(neg + n * 0.012, 1.55, f"Majority baseline: {neg / n:.1%} accuracy", va="center")
    ax.set_xlabel("Rows after removing exact copies")
    ax.set_title(f"Class balance after removing exact copies (n = {n})")
    save(fig, "class_counts.png")


def fig_hist(M, y):
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.6))
    for ax, f in zip(axes.ravel(), FEATURES):
        edges = np.histogram_bin_edges(M[f].dropna(), bins=20)
        for cls, col, ls in [(0, LIGHT, "-"), (1, MID, "--")]:
            v = M.loc[y == cls, f].dropna()
            ax.hist(v, bins=edges, color=col, edgecolor=INK, lw=0.3, alpha=0.8)
            ax.axvline(v.median(), color=INK, ls=ls, lw=1.8)
        ax.set_title(pretty(f))
        ax.set_xlabel(f"{int(M[f].isna().sum())} masked")
    fig.legend(handles=[Patch(facecolor=LIGHT, edgecolor=INK, label="Negative"), Patch(facecolor=MID, edgecolor=INK, label="Positive"),
                        Line2D([], [], color=INK, ls="-", lw=1.8, label="Median, negative"),
                        Line2D([], [], color=INK, ls="--", lw=1.8, label="Median, positive")],
               loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Feature distributions by outcome (masked smaller training portion)")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(FIG / "histograms_by_outcome.png", dpi=DPI)
    plt.close(fig)


def fig_kendall(M, y):
    K = M.assign(outcome=y).corr(method="kendall")
    A = np.abs(K.values)
    vmax = A[np.tril_indices(len(K), -1)].max()
    shown = np.where(np.triu(np.ones_like(A, bool), k=1), np.nan, A)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(shown, cmap="Greys", vmin=0, vmax=vmax)
    for i in range(len(K)):
        for j in range(i + 1):
            ax.text(j, i, f"{K.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if A[i, j] > 0.6 * vmax else INK)
    ax.set_xticks(range(len(K)), [pretty(c) for c in K.columns], rotation=45, ha="right")
    ax.set_yticks(range(len(K)), [pretty(c) for c in K.columns])
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Absolute Kendall tau (cells show signed tau)")
    ax.set_title("Kendall correlation, lower half (masked smaller training portion)")
    save(fig, "kendall_lower.png")


def band(s, edges, labels):
    b = pd.cut(s, edges, labels=labels, right=False).astype(object)
    b[s.isna()] = MISS
    return b


def fig_bands(M, y):
    gl = band(M["glucose"], [0, 100, 126, np.inf], ["<100", "100-125", "126+"])
    bm = band(M["bmi"], [0, 25, 30, np.inf], ["<25", "25-29.9", "30+"])
    gcat, bcat = [MISS, "<100", "100-125", "126+"], [MISS, "<25", "25-29.9", "30+"]
    rate = y.groupby([gl, bm]).mean().unstack().reindex(index=gcat, columns=bcat)
    cnt = y.groupby([gl, bm]).size().unstack().reindex(index=gcat, columns=bcat).fillna(0).astype(int)
    shades, hatches, w = ["#f2f2f2", "#bdbdbd", "#757575", "#2b2b2b"], ["//", "\\\\", "xx", ".."], 0.2
    fig, ax = plt.subplots(figsize=(11, 5.4))
    for j, b in enumerate(bcat):
        x = np.arange(len(gcat)) + (j - 1.5) * w
        h = rate[b].fillna(0).values
        ax.bar(x, h, w * 0.95, color=shades[j], edgecolor=INK, hatch=hatches[j], lw=0.8)
        for xi, hi, ni in zip(x, h, cnt[b].values):
            if ni:
                ax.text(xi, hi + 0.01, f"n={ni}", ha="center", fontsize=7, rotation=90, va="bottom")
    ax.axhline(y.mean(), color=INK, ls=":", lw=1.2)
    ax.set_xticks(range(len(gcat)), gcat)
    ax.set_ylim(0, 1.4)
    ax.set_xlabel("Glucose band (mg/dL)")
    ax.set_ylabel("Positive rate")
    ax.set_title("Positive rate by glucose band and BMI band (masked smaller training portion)")
    handles = [Patch(facecolor=shades[j], edgecolor=INK, hatch=hatches[j], label=b) for j, b in enumerate(bcat)]
    handles.append(Line2D([], [], color=INK, ls=":", label=f"Overall rate {y.mean():.1%}"))
    ax.legend(handles=handles, title="BMI band (kg/m2)", frameon=False, loc="upper left", ncol=5)
    save(fig, "positive_rate_glucose_bmi.png")


def fig_confusion(rec):
    c = rec["confusion"]
    m = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4.4))
    im = ax.imshow(m, cmap="Greys", vmin=0)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, m[i, j], ha="center", va="center", fontsize=16, color="white" if m[i, j] > m.max() * 0.55 else INK)
    ax.set_xticks([0, 1], ["Negative", "Positive"])
    ax.set_yticks([0, 1], ["Negative", "Positive"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Rows")
    ax.set_title(f"{CUT_TITLE[rec['cut']]}, {rec['algorithm']}, {rec['tuning']}")
    slug = lambda s: s.lower().replace(" ", "_")
    save(fig, f"confusion_{rec['cut']}_{slug(rec['algorithm'])}_{slug(rec['tuning'])}.png")


def fig_importances(recs):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, r in zip(axes.ravel(), [r for r in recs if r["tuning"] == "grid searched"]):
        s = pd.Series(r["importances"]).sort_values()
        ax.barh([pretty(i) for i in s.index], s.values, color=INK)
        ax.set_title(f"{CUT_TITLE[r['cut']]}, {r['algorithm']}")
        ax.set_xlabel(f"Importance ({r['importance_type']})")
    fig.suptitle("Named feature importances, grid searched models")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / "importances.png", dpi=DPI)
    plt.close(fig)


def age_bands(X, idx):
    """Quartile cut points of the masked ages in idx, and the band labels they make."""
    q = np.unique(np.quantile(mask_invalid(X.loc[idx])["age"].dropna(), [0.25, 0.5, 0.75])).astype(int)
    labels = [f"up to {q[0]}"] + [f"{a + 1} to {b}" for a, b in zip(q[:-1], q[1:])] + [f"over {q[-1]}"]
    return [int(v) for v in q], [-np.inf, *q, np.inf], labels


def age_table(algo, cut, X, preds, y, split, edges, labels):
    """Masked age results for one grid searched model on one cut: every band with n, error count and error rate.
    The error rate is null (None) for an empty group."""
    te = split[cut][1]
    age = mask_invalid(X.loc[te])["age"]
    b = pd.cut(age, edges, labels=labels).astype(object)
    b[age.isna()] = MISS
    wrong = pd.Series((preds[(cut, algo, "grid searched")] != y.loc[te].values).astype(int), index=te)
    out = []
    for c in labels + [MISS]:
        m = (b == c).values
        n, k = int(m.sum()), int(wrong.values[m].sum())
        out.append({"band": c, "n": n, "errors": k, "error_rate": k / n if n else None})
    return out


def fig_age_errors(algo, inner, tables):
    cats = [r["band"] for r in tables[next(iter(CUTS))]]
    xs = np.arange(len(cats))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    for ax, cut in zip(axes, CUTS):
        t = tables[cut]
        total, wrong = sum(r["n"] for r in t), sum(r["errors"] for r in t)
        for x, r in zip(xs, t):
            if r["n"]:  # an empty group gets no bar
                ax.bar(x, r["error_rate"], 0.6, color=MID, edgecolor=INK, hatch="//")
            ax.text(x, 1.04, f"n={r['n']}\nerrors {r['errors']}", ha="center", va="bottom", fontsize=8)  # fixed row, clear of the dotted line
        ax.axhline(wrong / total, color=INK, ls=":", lw=1.2)
        ax.set_xticks(xs, cats, rotation=25, ha="right", rotation_mode="anchor")
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_ylim(0, 1.22)
        ax.set_xlabel("Age band (years, bands from the smaller training portion)")
        ax.set_title(CUT_TITLE[cut])
        ax.legend(handles=[Patch(facecolor=MID, edgecolor=INK, hatch="//", label=f"{algo}, grid searched"),
                           Line2D([], [], color=INK, ls=":", label=f"Overall test error {wrong / total:.1%} ({wrong} of {total})")],
                  frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    axes[0].set_ylabel("Error rate on test rows")
    fig.suptitle(f"Age band error rates for {algo}, chosen by inner validation ROC AUC "
                 f"(random forest {inner['Random forest']:.4f}, XGBoost {inner['XGBoost']:.4f})")
    save(fig, "age_errors.png")


def curve(kind, factory, Xa, Xb, ya, yb):
    """Curve on the inner fit rows (Xa) with the shared validation rows (Xb) as the validation side."""
    prep = make_pipeline().fit(Xa)
    Za, Zb = prep.transform(Xa).values, prep.transform(Xb).values
    m = factory()
    m.set_params(n_estimators=CURVE_MAX)
    m.fit(Za, ya)
    if kind == "trees":
        Pa = np.array([t.predict_proba(Za)[:, 1] for t in m.estimators_])
        Pb = np.array([t.predict_proba(Zb)[:, 1] for t in m.estimators_])
        auc = lambda P, y, k: roc_auc_score(y, P[:k].mean(0))
        tr = [auc(Pa, ya, k) for k in range(1, CURVE_MAX + 1)]
        va = [auc(Pb, yb, k) for k in range(1, CURVE_MAX + 1)]
    else:
        tr = [roc_auc_score(ya, m.predict_proba(Za, iteration_range=(0, k))[:, 1]) for k in range(1, CURVE_MAX + 1)]
        va = [roc_auc_score(yb, m.predict_proba(Zb, iteration_range=(0, k))[:, 1]) for k in range(1, CURVE_MAX + 1)]
    best = int(np.argmax(va)) + 1
    return {"inner_split_test_size": 0.25, "inner_train_rows": len(ya), "inner_validation_rows": len(yb),
            "validation_rows": "the shared validation rows listed under meta.shared_validation_rows",
            "x": list(range(1, CURVE_MAX + 1)), "train_roc_auc": tr, "validation_roc_auc": va,
            "best_count": best, "best_validation_roc_auc": va[best - 1]}


def fig_curve(name, kind, label, c):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(c["x"], c["train_roc_auc"], color=MID, ls="--", marker="s", ms=4, label="Inner training")
    ax.plot(c["x"], c["validation_roc_auc"], color=INK, marker="o", ms=4, label="Inner validation")
    ax.axvline(c["best_count"], color=INK, ls=":", lw=1)
    ax.set_xticks([1, 10, 20, 30, 40, 50])
    ax.set_xlim(-2, 53)  # room beyond the first and last markers
    ax.margins(y=0.12)
    ax.set_xlabel(label)
    ax.set_ylabel("ROC AUC")
    ax.set_title(f"{name}: ROC AUC by {label.lower()} (shared validation rows held out of the smaller training portion; "
                 f"best validation at {c['best_count']})")
    ax.legend(frameon=False, loc="lower right")
    save(fig, f"curve_{kind}.png")


# ---------------------------------------------------------------- summary
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set, np.ndarray)):
        return [clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, Path):
        return str(o)
    return o


def main():
    FIG.mkdir(exist_ok=True)
    path = find_workbook()
    print(f"workbook: {rel(path)}")
    df, rows, n_dup, n_raw, audit = load(path)
    X, y = df[FEATURES], df["outcome"]
    n, pos = len(df), int(y.sum())
    neg = n - pos
    rate = pos / n
    if neg + pos != n or round(rate, 3) != REPORTED_POSITIVE_RATE:
        raise SystemExit(f"Class totals {neg}/{pos} give positive rate {rate:.4f}, expected {REPORTED_POSITIVE_RATE}")
    print(f"{n_raw} raw rows, {n_dup} exact copies dropped, {n} rows ({neg} negative, {pos} positive, rate {rate:.4f})")

    split = {}
    for cut, ts in CUTS.items():
        tr, te = train_test_split(df.index.to_numpy(), test_size=ts, stratify=y, random_state=SEED)
        for part in (tr, te):
            assert abs(y.loc[part].mean() - REPORTED_POSITIVE_RATE) < 0.005, "split proportion drifted"
        split[cut] = (tr, te)
    safe = np.intersect1d(*(split[c][0] for c in CUTS))  # the smaller training portion, inside both training parts
    (a_tr, a_te), (b_tr, b_te) = ((set(split[c][0]), set(split[c][1])) for c in CUTS)
    overlap = {"train_with_train": len(a_tr & b_tr), "test_with_test": len(a_te & b_te),
               "train_78_22_with_test_65_35": len(a_tr & b_te), "test_78_22_with_train_65_35": len(a_te & b_tr),
               "test_78_22_inside_test_65_35": a_te <= b_te, "train_65_35_inside_train_78_22": b_tr <= a_tr,
               "smaller_training_portion_rows": len(safe)}
    print("row overlap between the cuts: " + ", ".join(f"{k} {v}" for k, v in overlap.items()))

    # shared validation rows: one holdout from the smaller training portion, used by the curves and removed from every fit
    curve_fit, shared_val = train_test_split(safe, test_size=0.25, stratify=y.loc[safe], random_state=SEED)
    hold = set(int(i) for i in shared_val)
    fit = {c: np.array([i for i in split[c][0] if i not in hold]) for c in CUTS}
    xl = lambda idx: sorted(int(rows.loc[i]) for i in idx)  # Excel row numbers
    folds = {c: list(cv().split(X.loc[fit[c]], y.loc[fit[c]])) for c in CUTS}  # the folds the grids use, built on fit rows only
    fold_rows = {c: [fit[c][va] for _, va in folds[c]] for c in CUTS}
    Xe, ye = X.loc[curve_fit], y.loc[curve_fit]  # error example rows: smaller training portion minus the shared validation rows
    ex_folds = list(cv().split(Xe, ye))
    ex_fold_rows = [curve_fit[va] for _, va in ex_folds]
    checks = {"in_fit_rows_cut_78_22": len(hold & set(fit["cut_78_22"])), "in_fit_rows_cut_65_35": len(hold & set(fit["cut_65_35"])),
              "in_grid_folds_cut_78_22": len(hold & set(int(i) for f in folds["cut_78_22"] for part in f for i in fit["cut_78_22"][part])),
              "in_grid_folds_cut_65_35": len(hold & set(int(i) for f in folds["cut_65_35"] for part in f for i in fit["cut_65_35"][part])),
              "in_error_example_rows": len(hold & set(int(i) for i in curve_fit)),
              "in_test_rows_cut_78_22": len(hold & set(split["cut_78_22"][1])), "in_test_rows_cut_65_35": len(hold & set(split["cut_65_35"][1]))}
    assert not any(checks.values()), f"shared validation rows leaked: {checks}"
    print(f"shared validation rows: {len(hold)}, fit rows {len(fit['cut_78_22'])} (78/22) and {len(fit['cut_65_35'])} (65/35), "
          f"error example rows {len(curve_fit)}, overlaps with fits, folds and example: {sum(checks.values())}")

    Ms, ys = mask_invalid(X.loc[safe]), y.loc[safe]
    fig_counts(neg, pos)
    fig_hist(Ms, ys)
    fig_kendall(Ms, ys)
    fig_bands(Ms, ys)

    models, recs, preds = specs(), [], {}
    for cut in CUTS:
        tr, te = fit[cut], split[cut][1]
        for algo, (factory, grid) in models.items():
            for tuned in (False, True):
                rec, pred = fit_one(cut, algo, tuned, factory, grid, X.loc[tr], y.loc[tr], X.loc[te], y.loc[te], folds[cut])
                recs.append(rec)
                preds[(cut, algo, rec["tuning"])] = pred
                fig_confusion(rec)
                print(f"{cut} | {algo} | {rec['tuning']}")
                print("  " + ", ".join(f"{k} {v:.4f}" for k, v in rec["scores"].items()))
    fig_importances(recs)

    Xa, Xb, ya, yb = X.loc[curve_fit], X.loc[shared_val], y.loc[curve_fit], y.loc[shared_val]
    curves = {"Random forest": curve("trees", models["Random forest"][0], Xa, Xb, ya, yb),
              "XGBoost": curve("rounds", models["XGBoost"][0], Xa, Xb, ya, yb)}
    fig_curve("Random forest", "random_forest_trees", "Number of trees", curves["Random forest"])
    fig_curve("XGBoost", "xgboost_rounds", "Boosting rounds", curves["XGBoost"])

    inner = {a: c["best_validation_roc_auc"] for a, c in curves.items()}
    featured = max(inner, key=inner.get)  # inner validation alone decides, a tie goes to the first listed
    cut_points, edges, labels = age_bands(X, safe)
    age_tables = {a: {c: age_table(a, c, X, preds, y, split, edges, labels) for c in CUTS} for a in models}
    fig_age_errors(featured, inner, age_tables[featured])
    print(f"featured age error model: {featured} (inner validation ROC AUC {inner[featured]:.4f})")
    for c in CUTS:
        print(f"  {c} age bands: " + "; ".join(f"{r['band']} n={r['n']} errors={r['errors']}" for r in age_tables[featured][c]))

    # error example: chosen from out of fold predictions on the example rows only, shared validation rows excluded
    oof = cross_val_predict(make_pipeline(models["Random forest"][0]()), Xe, ye, cv=ex_folds, method="predict_proba", n_jobs=1)[:, 1]
    i = int(np.argmax(np.abs(oof - ye.values)))
    example = {"excel_row": int(rows.loc[curve_fit[i]]), "true_class": int(ye.iloc[i]), "out_of_fold_probability_positive": oof[i],
               "chosen_by": "largest absolute gap between out of fold probability and label, random forest, "
                            "smaller training portion minus the shared validation rows",
               "masked_values": mask_invalid(Xe).iloc[i].to_dict(), "example_rows": len(curve_fit),
               "fold_validation_excel_rows": [xl(f) for f in ex_fold_rows]}

    # impossible ages: follow each one through the splits
    bad = df.index[(df["age"] < 18) | (df["age"] > 100)]
    in_fit = {c: set(int(i) for i in fit[c]) for c in CUTS}
    in_test = {c: set(int(i) for i in split[c][1]) for c in CUTS}
    role = lambda i, c: ("test rows" if i in in_test[c] else "fit rows" if i in in_fit[c]
                         else "shared validation rows, left out of the fit" if i in hold else "not placed")
    age_trace = [{"excel_row": int(rows.loc[i]), "raw_age": float(df.loc[i, "age"]), "outcome": int(y.loc[i]),
                  "age_after_masking": "missing", "age_isna_flag": 1,
                  "in_smaller_training_portion": bool(i in set(int(s) for s in safe)),
                  "curve_role": ("shared validation rows" if i in hold else "curve fit rows" if i in set(int(s) for s in curve_fit) else "not used by the curves"),
                  "by_cut": {c: {"role": role(int(i), c),
                                 "age_group_in_results": MISS if i in in_test[c] else "not a test row"} for c in CUTS}} for i in bad]
    for t in age_trace:
        print(f"impossible age, Excel row {t['excel_row']}: raw age {t['raw_age']:g}, " +
              ", ".join(f"{c} {v['role']}" for c, v in t["by_cut"].items()))

    summary = {
        "meta": {"seed": SEED, "workbook": rel(path), "dpi": DPI, "native_threads": 1,
                 "raw_rows": n_raw, "exact_copies_dropped": n_dup, "rows_after_dedupe": n,
                 "raw_audit_before_dedupe": audit,
                 "class_totals": {"negative": neg, "positive": pos, "positive_rate": rate,
                                  "majority_baseline_accuracy": neg / n, "reported_positive_rate": REPORTED_POSITIVE_RATE,
                                  "matches_reported": True},
                 "class_weights": {"negative": 1.0, "positive": 1.0,
                                   "meaning": "uniform for both classes in both algorithms and both grids, no resampling"},
                 "shared_validation_rows": {
                     "description": "25 percent stratified holdout (seed 709) of the smaller training portion, the same rows the "
                                    "curves validate on. Left out of both cuts' main fits, every grid search fold and the error example.",
                     "count": len(hold), "positive_rate": y.loc[shared_val].mean(),
                     "dataframe_index": sorted(hold), "excel_rows": xl(hold),
                     "rows_found_in_excluded_places": checks},
                 "cuts": {c: {"test_size": CUTS[c], "train_rows_before_exclusion": len(split[c][0]),
                              "fit_rows": len(fit[c]), "test_rows": len(split[c][1]),
                              "fit_positive_rate": y.loc[fit[c]].mean(), "test_positive_rate": y.loc[split[c][1]].mean(),
                              "fit_excel_rows": xl(fit[c]), "test_excel_rows": xl(split[c][1]),
                              "grid_fold_validation_excel_rows": [xl(f) for f in fold_rows[c]]}
                          for c in CUTS},
                 "row_overlap_between_cuts": overlap,
                 "fit_rows_in_both_cuts": len(set(fit["cut_78_22"]) & set(fit["cut_65_35"])),
                 "impossible_age_rows": age_trace,
                 "featured_age_error_model": {"algorithm": featured, "tuning": "grid searched",
                                              "inner_validation_roc_auc": inner,
                                              "selected_by": "best validation ROC AUC on the shared validation rows, "
                                                             "test rows not used",
                                              "tie_rule": "first listed algorithm wins"},
                 "score_order": list(recs[0]["scores"])},
        "models": recs, "curves": curves, "error_example": example,
        "age_error_results": {"masked_age": "ages below 18 or above 100 count as missing, with the true missing ages",
                              "quartile_cut_points_from_smaller_training_portion": cut_points,
                              "null_rate_means": "the group is empty in that cut's test rows, so no rate exists and no bar is drawn",
                              "featured_model": featured, "by_model_and_cut": age_tables},
    }
    (HERE / "results_summary.json").write_text(json.dumps(clean(summary), indent=2, allow_nan=False))
    print(f"wrote results_summary.json and {len(list(FIG.glob('*.png')))} figures in {rel(FIG)}/")


if __name__ == "__main__":
    main()
