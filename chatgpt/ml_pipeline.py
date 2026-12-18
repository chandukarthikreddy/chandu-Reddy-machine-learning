"""
MLNN classification experiment.

Permanent curve validation holdouts.
Featured model selection using the 65/35 cut only.
Outputs: figures/ and results_summary.json.
"""

# ============================================================
# 1. Imports and settings
# ============================================================

import os

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"

import json
import math
import re
import sys
import warnings

from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
import openpyxl
import sklearn
import xgboost

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from matplotlib.lines import Line2D
from threadpoolctl import threadpool_limits

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
    train_test_split,
    cross_validate,
)

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    log_loss,
    confusion_matrix,
    make_scorer,
)

from sklearn.inspection import permutation_importance
from sklearn.exceptions import ConvergenceWarning

from xgboost import XGBClassifier


SEED = 709
N_JOBS = 1
N_FOLDS = 5
DPI = 300
CURVE_FRACTION = 0.20

CODE_DIR = Path(__file__).parent
DATA_DIR = CODE_DIR.parent / "data"
FIGURES_DIR = CODE_DIR / "figures"
SUMMARY_PATH = CODE_DIR / "results_summary.json"

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

TARGET = "Outcome"

FLAGS = [
    f"{feature}_isna"
    for feature in FEATURES
]

MODEL_FEATURES = FEATURES + FLAGS

ZERO_COLUMNS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

SPLITS = {
    "78_22": 0.22,
    "65_35": 0.35,
}

PARTITION_NAMES = [
    "main_training",
    "curve_validation",
    "outer_test",
]

MODELS = [
    "RandomForest",
    "XGBoost",
]

VARIANTS = [
    "default",
    "tuned",
]

GRIDS = {
    "RandomForest": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [5, None],
        "model__min_samples_leaf": [1, 4],
    },

    "XGBoost": {
        "model__n_estimators": [100, 200],
        "model__max_depth": [3, 5],
        "model__learning_rate": [0.05, 0.10],
    },
}

TREE_COUNTS = [
    1, 10, 25, 50, 75, 100, 150, 200
]

MISSING_MARKERS = {
    "?", "n/a", "missing", "null", "none", "-999"
}

POSITIVE_LABELS = {
    "1", "yes", "positive", "pos", "true"
}

NEGATIVE_LABELS = {
    "0", "no", "negative", "neg", "false"
}

AGE_MISSING_LABEL = "Missing / Out-of-range"

AGE_GROUPS = [
    "18 to 29",
    "30 to 39",
    "40 to 49",
    "50 to 59",
    "60 to 69",
    "70 to 100",
    AGE_MISSING_LABEL,
]

CHARCOAL = "#222222"
DARK_GREY = "#606060"
LIGHT_GREY = "#D5D5D5"

DISPLAY_NAMES = {
    "BloodPressure": "Blood pressure",
    "SkinThickness": "Skin thickness",
    "DiabetesPedigreeFunction": "Diabetes pedigree",
}

np.random.seed(SEED)


# ============================================================
# 2. Helpers and strict JSON
# ============================================================

def divide(a, b):
    return a / b if b else np.nan


def display_name(feature):

    if feature.endswith("_isna"):
        name = feature.removesuffix("_isna")

        return (
            DISPLAY_NAMES.get(name, name)
            + " missing"
        )

    return DISPLAY_NAMES.get(
        feature,
        feature,
    )


def balance(y):

    counts = pd.Series(y).value_counts()

    negative = int(counts.get(0, 0))
    positive = int(counts.get(1, 0))

    total = negative + positive

    return {
        "total": total,
        "negative": negative,
        "positive": positive,

        "negative_percentage":
            100 * divide(negative, total),

        "positive_percentage":
            100 * divide(positive, total),
    }


def json_safe(value):

    if value is None or value is pd.NA:
        return None

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())

    if isinstance(value, dict):
        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, set):
        return json_safe(sorted(value))

    if isinstance(value, (list, tuple)):
        return [
            json_safe(item)
            for item in value
        ]

    if isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, Path):
        return value.as_posix()

    if isinstance(value, BaseEstimator):

        return {
            "class": type(value).__name__,
            "parameters": json_safe(
                value.get_params(deep=False)
            ),
        }

    raise TypeError(
        f"Unsupported JSON value: {type(value).__name__}"
    )


def write_json(summary):

    with SUMMARY_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            json_safe(summary),
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        file.write("\n")

    def reject_constant(token):
        raise ValueError(
            f"Invalid JSON constant: {token}"
        )

    with SUMMARY_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        json.load(
            file,
            parse_constant=reject_constant,
        )


def find_workbook():

    preferred = sorted(
        DATA_DIR.glob("MLNN_assignment_data_2026A*.xlsx")
    )

    files = preferred or sorted(
        path
        for path in DATA_DIR.glob("*.xlsx")
        if not path.name.startswith("~$")
    )

    if len(files) != 1:

        raise FileNotFoundError(
            "Keep exactly one assignment workbook "
            "in ../data/"
        )

    return files[0]


# ============================================================
# 3. Recover raw workbook values
# ============================================================

def recover_value(value, column):

    if column == TARGET:

        if isinstance(value, str):

            token = value.strip().lower()

            if token in POSITIVE_LABELS:
                return 1, "outcome_label"

            if token in NEGATIVE_LABELS:
                return 0, "outcome_label"

        elif value in (0, 1):
            return int(value), "unchanged"

        raise ValueError(
            f"Unknown outcome: {value!r}"
        )

    if value is None:
        return np.nan, "empty_cell"

    if not isinstance(value, str):
        return value, "unchanged"

    token = value.strip()

    if token.lower() in MISSING_MARKERS:
        return np.nan, "missing_marker"

    if token.lower() == "zero":
        return 0.0, "zero_word"

    if re.fullmatch(
        r'"[+-]?\d+(?:\.\d+)?"',
        token,
    ):
        return float(token[1:-1]), "quoted_number"

    if re.fullmatch(
        r"[+-]?\d+,\d+",
        token,
    ):
        return (
            float(token.replace(",", ".")),
            "decimal_comma",
        )

    if re.fullmatch(
        r"[+-]?\d+(?:\.\d+)?\s*(mg/dL|mmHg|kg/m2)",
        token,
        flags=re.IGNORECASE,
    ):

        number = re.match(
            r"[+-]?\d+(?:\.\d+)?",
            token,
        ).group()

        return float(number), "number_with_unit"

    if re.fullmatch(
        r"[+-]?\d+(?:\.\d+)?",
        token,
    ):
        return float(token), "numeric_text"

    raise ValueError(
        f"Unexpected value in {column}: {value!r}"
    )


def read_workbook(path):

    workbook = openpyxl.load_workbook(
        path,
        data_only=False,
    )

    sheet = workbook["Data"]

    expected_headers = [
        "pregnancies",
        "glucose_level (mg/dl)",
        "blood pressure",
        "skin_thickness",
        "insulin (mu u/ml)",
        "bmi",
        "diabetes_pedigree_func",
        "age",
        "outcome / target",
    ]

    actual_headers = [
        str(sheet.cell(2, col).value).strip().lower()
        for col in range(1, 10)
    ]

    if actual_headers != expected_headers:
        workbook.close()
        raise ValueError("Unexpected workbook headers.")

    records = []
    audit = []
    duplicates = []
    seen = {}

    for cells in sheet.iter_rows(
        min_row=3,
        max_col=9,
    ):

        if all(cell.value is None for cell in cells):
            continue

        row = cells[0].row

        signature = tuple(
            (cell.data_type, cell.value)
            for cell in cells
        )

        first_row = seen.setdefault(
            signature,
            row,
        )

        duplicate = first_row != row

        if duplicate:

            duplicates.append({
                "original_excel_row": first_row,
                "duplicate_excel_row": row,
            })

        record = {"excel_row": row}

        for column, cell in zip(
            FEATURES + [TARGET],
            cells,
        ):

            value, marker = recover_value(
                cell.value,
                column,
            )

            record[column] = value

            rule = ""

            if pd.isna(value):
                rule = "already_missing"

            elif column in ZERO_COLUMNS and value == 0:
                rule = "mask_zero"

            elif column == "Age" and not 18 <= value <= 100:
                rule = "mask_age_out_of_range"

            if marker != "unchanged" or rule:

                audit.append({
                    "excel_row": row,
                    "cell": cell.coordinate,
                    "column": column,
                    "excel_type": cell.data_type,
                    "raw_value_repr": repr(cell.value),
                    "marker": marker,
                    "recovered_value": value,
                    "masking_rule": rule,
                    "raw_duplicate": duplicate,
                })

        records.append(record)

    workbook.close()

    original = pd.DataFrame(
        records
    ).set_index("excel_row")

    audit_df = pd.DataFrame(audit)

    by_marker = (
        audit_df.groupby(
            [
                "column",
                "marker",
                "raw_value_repr",
                "masking_rule",
            ],
            dropna=False,
        )
        .agg(
            count=("cell", "size"),
            duplicate_count=("raw_duplicate", "sum"),
        )
        .reset_index()
    )

    by_column = (
        audit_df.groupby(
            ["column", "marker"],
            dropna=False,
        )
        .agg(
            count=("cell", "size"),
            duplicate_count=("raw_duplicate", "sum"),
        )
        .reset_index()
    )

    cleaned = original.drop(
        index=[
            item["duplicate_excel_row"]
            for item in duplicates
        ]
    ).copy()

    cleaned[FEATURES] = cleaned[FEATURES].apply(
        pd.to_numeric,
        errors="raise",
    )

    cleaned[TARGET] = cleaned[TARGET].astype(int)

    assert cleaned[TARGET].isin([0, 1]).all()

    information = {
        "workbook": f"../data/{path.name}",
        "worksheet": "Data",
        "original_rows": len(original),
        "cleaned_rows": len(cleaned),

        "raw_duplicates_removed":
            len(duplicates),

        "normalized_duplicates_retained":
            int(cleaned.duplicated().sum()),

        "original_class_balance":
            balance(original[TARGET]),

        "cleaned_class_balance":
            balance(cleaned[TARGET]),

        "exact_raw_duplicates":
            duplicates,

        "raw_cell_audit":
            audit,

        "audit_by_marker_and_column":
            by_marker.to_dict("records"),

        "audit_by_column":
            by_column.to_dict("records"),

        "missing_after_text_recovery":
            cleaned[FEATURES].isna().sum().to_dict(),
    }

    return cleaned, information


# ============================================================
# 4. Fold local preprocessing
# ============================================================

def mask_values(X):

    if isinstance(X, pd.DataFrame):

        X = X.loc[:, FEATURES].copy()

    else:

        X = pd.DataFrame(
            X,
            columns=FEATURES,
        )

    X = X.astype(float)

    X[ZERO_COLUMNS] = X[ZERO_COLUMNS].mask(
        X[ZERO_COLUMNS].eq(0)
    )

    X["Age"] = X["Age"].where(
        X["Age"].between(
            18,
            100,
            inclusive="both",
        )
    )

    return X


class ClinicalPreprocessor(
    BaseEstimator,
    TransformerMixin,
):

    def __init__(self, random_state=SEED):
        self.random_state = random_state

    def fit(self, X, y=None):

        masked = mask_values(X)

        # Capture flags before fitting the imputer.
        self.fit_flags_ = masked.isna().to_numpy(
            dtype=np.int8
        )

        self.fit_missing_counts_ = dict(zip(
            FLAGS,
            self.fit_flags_.sum(axis=0),
        ))

        self.imputer_ = IterativeImputer(
            estimator=Ridge(alpha=1.0),
            random_state=self.random_state,
        )

        imputed = self.imputer_.fit_transform(
            masked
        )

        self.scaler_ = RobustScaler()

        self.scaler_.fit(imputed)

        self.n_features_in_ = len(FEATURES)

        return self

    def transform(self, X):

        masked = mask_values(X)

        # Capture flags before transforming with the imputer.
        flags = masked.isna().to_numpy(
            dtype=np.int8
        )

        imputed = self.imputer_.transform(
            masked
        )

        scaled = self.scaler_.transform(
            imputed
        )

        result = np.column_stack([
            scaled,
            flags,
        ])

        if result.shape[1] != 16:
            raise ValueError(
                "Expected sixteen transformed features."
            )

        if not np.isfinite(result).all():
            raise ValueError(
                "Nonfinite transformed values."
            )

        return result

    def get_feature_names_out(
        self,
        input_features=None,
    ):
        return np.asarray(
            MODEL_FEATURES,
            dtype=object,
        )


# ============================================================
# 5. Permanent data partitioning
# ============================================================

def make_partitions(X, y):

    partitions = {}

    for split_name, test_fraction in SPLITS.items():

        # Recreate the original outer split without changing
        # the ordering, seed or stratification.
        X_outer, X_test, y_outer, y_test = (
            train_test_split(
                X,
                y,
                test_size=test_fraction,
                stratify=y,
                random_state=SEED,
            )
        )

        # Recreate the existing reserved curve holdout.
        # X_curve never returns to this cut's main training.
        X_main, X_curve, y_main, y_curve = (
            train_test_split(
                X_outer,
                y_outer,
                test_size=CURVE_FRACTION,
                stratify=y_outer,
                random_state=SEED,
            )
        )

        partitions[split_name] = {
            "main_training": (X_main, y_main),
            "curve_validation": (X_curve, y_curve),
            "outer_test": (X_test, y_test),
        }

    return partitions


def intersect_rows(left, right):

    rows = sorted(
        set(left) & set(right)
    )

    return {
        "shared_row_count": len(rows),
        "shared_excel_rows": rows,
    }


def audit_partitions(partitions, X):

    membership = {}

    within_cut = {}

    cv_folds = {}

    cv_indices = {}

    for split_name, partition in partitions.items():

        membership[split_name] = {
            name: set(
                partition[name][0].index
            )
            for name in PARTITION_NAMES
        }

        sets = membership[split_name]

        within_cut[split_name] = {}

        for left, right in combinations(
            PARTITION_NAMES,
            2,
        ):

            result = intersect_rows(
                sets[left],
                sets[right],
            )

            within_cut[split_name][
                f"{left}_and_{right}"
            ] = result

            if result["shared_row_count"]:

                raise RuntimeError(
                    f"Within cut overlap in {split_name}: "
                    f"{left} and {right}"
                )

        combined_rows = set().union(
            *sets.values()
        )

        assert combined_rows == set(X.index)

        # Create the actual five folds used by every search
        # and default model cross validation in this cut.
        X_main, y_main = partition[
            "main_training"
        ]

        splitter = StratifiedKFold(
            n_splits=N_FOLDS,
            shuffle=True,
            random_state=SEED,
        )

        folds = list(
            splitter.split(
                X_main,
                y_main,
            )
        )

        cv_indices[split_name] = folds

        cv_folds[split_name] = []

        forbidden = (
            sets["curve_validation"]
            | sets["outer_test"]
        )

        for number, (train_idx, val_idx) in enumerate(
            folds,
            start=1,
        ):

            train_rows = set(
                X_main.index[train_idx]
            )

            validation_rows = set(
                X_main.index[val_idx]
            )

            checks = {
                "training_and_cv_validation":
                    intersect_rows(
                        train_rows,
                        validation_rows,
                    ),

                "training_and_reserved_curve":
                    intersect_rows(
                        train_rows,
                        sets["curve_validation"],
                    ),

                "cv_validation_and_reserved_curve":
                    intersect_rows(
                        validation_rows,
                        sets["curve_validation"],
                    ),

                "training_and_outer_test":
                    intersect_rows(
                        train_rows,
                        sets["outer_test"],
                    ),

                "cv_validation_and_outer_test":
                    intersect_rows(
                        validation_rows,
                        sets["outer_test"],
                    ),
            }

            assert not (
                train_rows & forbidden
            )

            assert not (
                validation_rows & forbidden
            )

            assert all(
                item["shared_row_count"] == 0
                for item in checks.values()
            )

            cv_folds[split_name].append({
                "fold": number,
                "training_rows": sorted(train_rows),
                "validation_rows": sorted(validation_rows),
                "intersections": checks,
            })

    # Record all nine cross cut intersections.
    cross_cut = {}

    for left, right in product(
        PARTITION_NAMES,
        repeat=2,
    ):

        name = (
            f"78_22_{left}_"
            f"and_65_35_{right}"
        )

        cross_cut[name] = intersect_rows(
            membership["78_22"][left],
            membership["65_35"][right],
        )

    # Cross cut exposure is directional.
    exposure = {}

    for source, other in (
        ("78_22", "65_35"),
        ("65_35", "78_22"),
    ):

        for use in (
            "main_training",
            "curve_validation",
        ):

            exposure[
                f"{source}_outer_test_in_{other}_{use}"
            ] = intersect_rows(
                membership[source]["outer_test"],
                membership[other][use],
            )

    cross_cut_exposure = any(
        item["shared_row_count"] > 0
        for item in exposure.values()
    )

    # Ranking uses only 65/35 main training plus its own
    # permanently reserved curve validation observations.
    ranking_rows = (
        membership["65_35"]["main_training"]
        | membership["65_35"]["curve_validation"]
    )

    ranking_exposure = {
        split_name: intersect_rows(
            ranking_rows,
            membership[split_name]["outer_test"],
        )

        for split_name in SPLITS
    }

    ranking_has_test_exposure = any(
        item["shared_row_count"] > 0
        for item in ranking_exposure.values()
    )

    # Do not silently produce a featured ranking if a
    # different workbook breaks the required separation.
    if ranking_has_test_exposure:

        raise RuntimeError(
            "65/35 ranking data intersect an outer test set."
        )

    age_row_membership = []

    for row in (15, 91):

        if row not in X.index:
            continue

        for split_name, sets in membership.items():

            partition = next(
                name
                for name, rows in sets.items()
                if row in rows
            )

            age_row_membership.append({
                "excel_row": row,
                "raw_age": X.loc[row, "Age"],
                "split": split_name,
                "partition": partition,
                "included_in_main_fit":
                    partition == "main_training",
            })

    audit = {
        "within_cut_intersections":
            within_cut,

        "cross_cut_intersections":
            cross_cut,

        "cross_cut_exposure":
            cross_cut_exposure,

        "cross_cut_exposure_details":
            exposure,

        "main_cv_folds":
            cv_folds,

        "featured_ranking_split":
            "65_35",

        "featured_ranking_rows":
            sorted(ranking_rows),

        "featured_ranking_outer_test_intersections":
            ranking_exposure,

        "featured_ranking_has_outer_test_exposure":
            ranking_has_test_exposure,

        "invalid_age_row_membership":
            age_row_membership,
    }

    return audit, cv_indices


# ============================================================
# 6. Models, scoring and grid search
# ============================================================

def create_pipeline(model_name):

    if model_name == "RandomForest":

        model = RandomForestClassifier(
            random_state=SEED,
            n_jobs=1,
            class_weight=None,
        )

    elif model_name == "XGBoost":

        model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=1,
            random_state=SEED,
            n_jobs=1,
            nthread=1,
            verbosity=0,
        )

    else:
        raise ValueError(model_name)

    return Pipeline([
        ("prep", ClinicalPreprocessor()),
        ("model", model),
    ])


def specificity(y, prediction):

    return recall_score(
        y,
        prediction,
        pos_label=0,
        zero_division=0,
    )


def npv(y, prediction):

    return precision_score(
        y,
        prediction,
        pos_label=0,
        zero_division=0,
    )


SCORING = {
    "roc_auc": "roc_auc",
    "specificity": make_scorer(specificity),
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",

    "precision": make_scorer(
        precision_score,
        zero_division=0,
    ),

    "recall": make_scorer(
        recall_score,
        zero_division=0,
    ),

    "f1": make_scorer(
        f1_score,
        zero_division=0,
    ),

    "npv": make_scorer(npv),
    "mcc": "matthews_corrcoef",
    "neg_log_loss": "neg_log_loss",
}


def summarize_cv(results, best_index=None):

    summary = {}

    for metric in SCORING:

        if best_index is None:

            values = np.asarray(
                results[f"test_{metric}"]
            )

        else:

            values = np.asarray([
                results[
                    f"split{fold}_test_{metric}"
                ][best_index]

                for fold in range(N_FOLDS)
            ])

        name = metric

        if metric == "neg_log_loss":
            name = "log_loss"
            values = -values

        summary[name] = {
            "fold_scores": values,
            "mean": values.mean(),
            "std": values.std(),
        }

    return summary


def describe_forest_parameters(parameters):

    descriptions = {
        "max_depth": "Unbounded",
        "max_leaf_nodes": "Unbounded",
        "class_weight": "Disabled (unweighted)",
        "max_samples": "Full training sample size",
        "monotonic_cst": "Disabled",
        "max_features": "All features",
    }

    return {
        key: (
            descriptions.get(
                key.split("__")[-1],
                "Not applicable",
            )

            if value is None else value
        )

        for key, value in parameters.items()
    }


def fit_default(model_name, X_main, y_main, folds):

    pipeline = create_pipeline(
        model_name
    )

    results = cross_validate(
        pipeline,
        X_main,
        y_main,
        cv=folds,
        scoring=SCORING,
        n_jobs=1,
        error_score="raise",
    )

    # Final default fit uses main training only.
    pipeline.fit(
        X_main,
        y_main,
    )

    return pipeline, {
        "cross_validation":
            summarize_cv(results),

        "main_fit_excel_rows":
            X_main.index.tolist(),
    }


def fit_tuned(model_name, X_main, y_main, folds):

    search = GridSearchCV(
        estimator=create_pipeline(model_name),
        param_grid=GRIDS[model_name],
        scoring=SCORING,
        refit="roc_auc",
        cv=folds,
        n_jobs=1,
        return_train_score=True,
        error_score="raise",
    )

    # Neither curve validation nor outer test rows enter
    # this search or its final refit.
    search.fit(
        X_main,
        y_main,
    )

    results = search.cv_results_

    candidates = []

    for index, parameters in enumerate(
        results["params"]
    ):

        candidates.append({
            "candidate": index + 1,

            "parameters":
                describe_forest_parameters(
                    parameters
                ),

            "mean_training_roc_auc":
                results[
                    "mean_train_roc_auc"
                ][index],

            "mean_validation_roc_auc":
                results[
                    "mean_test_roc_auc"
                ][index],

            "std_validation_roc_auc":
                results[
                    "std_test_roc_auc"
                ][index],

            "validation_rank":
                results[
                    "rank_test_roc_auc"
                ][index],
        })

    information = {
        "best_candidate":
            search.best_index_ + 1,

        "best_parameters":
            describe_forest_parameters(
                search.best_params_
            ),

        "best_validation_roc_auc":
            search.best_score_,

        "cross_validation":
            summarize_cv(
                results,
                search.best_index_,
            ),

        "grid_candidates":
            candidates,

        "main_fit_excel_rows":
            X_main.index.tolist(),
    }

    return (
        search.best_estimator_,
        search.best_params_,
        information,
    )


# ============================================================
# 7. Actual fitted parameters
# ============================================================

def fitted_count(pipeline, model_name):

    model = pipeline.named_steps["model"]

    if model_name == "RandomForest":

        return len(
            model.estimators_
        )

    return model.get_booster().num_boosted_rounds()


def describe_native_config(config):

    if isinstance(config, list):

        return [
            describe_native_config(item)
            for item in config
        ]

    if not isinstance(config, dict):
        return config

    output = {}

    for key, value in config.items():

        if (
            key in {"max_depth", "max_leaves"}
            and str(value) == "0"
        ):
            output[key] = "Unbounded (0)"

        elif (
            key in {
                "max_delta_step",
                "reg_alpha",
                "alpha",
                "gamma",
                "min_split_loss",
            }
            and str(value) in {"0", "0.0"}
        ):
            output[key] = "Disabled (0)"

        elif (
            key == "monotone_constraints"
            and value == "()"
        ):
            output[key] = "Disabled"

        elif (
            key == "interaction_constraints"
            and value in ("", "[]")
        ):
            output[key] = "Disabled"

        else:
            output[key] = describe_native_config(
                value
            )

    return output


def resolved_parameters(pipeline, model_name):

    model = pipeline.named_steps["model"]

    prep = pipeline.named_steps["prep"]

    result = {
        "model_class": type(model).__name__,

        "actual_fitted_trees_or_rounds":
            fitted_count(
                pipeline,
                model_name,
            ),

        "workers": 1,

        "class_weighting": "Disabled",

        "preprocessing": {
            "original_features": FEATURES,

            "output_features": MODEL_FEATURES,

            "zero_masked_columns": ZERO_COLUMNS,

            "valid_age_range": [18, 100],

            "training_missing_flag_counts":
                prep.fit_missing_counts_,

            "imputer": {
                "class": "IterativeImputer",
                "estimator": "Ridge",
                "ridge_alpha": 1.0,
                "random_state": SEED,

                "maximum_iterations":
                    prep.imputer_.max_iter,

                "actual_iterations":
                    prep.imputer_.n_iter_,

                "initial_strategy":
                    prep.imputer_.initial_strategy,

                "tolerance":
                    prep.imputer_.tol,

                "imputation_order":
                    prep.imputer_.imputation_order,

                "posterior_sampling":
                    "Enabled"
                    if prep.imputer_.sample_posterior
                    else "Disabled",

                "minimum_value": "Unbounded",
                "maximum_value": "Unbounded",
            },

            "scaler": {
                "class": "RobustScaler",

                "parameters":
                    prep.scaler_.get_params(),

                "center":
                    prep.scaler_.center_,

                "scale":
                    prep.scaler_.scale_,
            },
        },
    }

    if model_name == "RandomForest":

        result["fitted_parameters"] = (
            describe_forest_parameters(
                model.get_params(deep=False)
            )
        )

        result["actual_tree_parameters"] = (
            describe_forest_parameters(
                model.estimators_[0].get_params(
                    deep=False
                )
            )
        )

        result["resolved_max_features_per_split"] = (
            model.estimators_[0].max_features_
        )

    else:

        booster = model.get_booster()

        config = json.loads(
            booster.save_config()
        )

        # Native resolved configuration replaces unset
        # sklearn wrapper parameter keys.
        result["fitted_parameters"] = (
            describe_native_config(config)
        )

        result["objective"] = "binary:logistic"
        result["evaluation_metric"] = "logloss"
        result["scale_pos_weight"] = 1
        result["early_stopping"] = "Disabled"
        result["missing_value_marker"] = "NaN"

        result["native_feature_count"] = (
            booster.num_features()
        )

        result["booster_attributes"] = (
            booster.attributes()
        )

    return result


# ============================================================
# 8. Plot settings
# ============================================================

def configure_plots():

    sns.set_theme(
        style="whitegrid",
        palette="Greys",
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": CHARCOAL,
        "axes.labelcolor": CHARCOAL,
        "axes.edgecolor": CHARCOAL,
        "xtick.color": CHARCOAL,
        "ytick.color": CHARCOAL,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#E8E8E8",
        "grid.linewidth": 0.65,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": DPI,
    })


def save_plot(fig, filename):

    fig.savefig(
        FIGURES_DIR / f"{filename}.png",
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.18,
    )

    plt.close(fig)


# ============================================================
# 9. Horizontal class balance and majority baseline
# ============================================================

def plot_class_balance(y):

    counts = y.value_counts().reindex(
        [0, 1],
        fill_value=0,
    )

    majority_count = int(counts.max())

    majority_class = int(counts.idxmax())

    majority_rate = majority_count / len(y)

    fig, ax = plt.subplots(
        figsize=(8.5, 4.2),
        constrained_layout=True,
    )

    bars = ax.barh(
        ["Negative (0)", "Positive (1)"],
        counts,
        color=[LIGHT_GREY, DARK_GREY],
        edgecolor=CHARCOAL,
        height=0.56,
    )

    ax.invert_yaxis()

    ax.bar_label(
        bars,
        labels=[
            f"{count:,} ({count / len(y):.1%})"
            for count in counts
        ],
        padding=8,
    )

    ax.axvline(
        majority_count,
        color=CHARCOAL,
        linestyle="--",
        linewidth=1.5,
        label=(
            f"Majority baseline: {majority_rate:.1%} "
            f"accuracy (class {majority_class})"
        ),
    )

    ax.set_xlim(
        0,
        majority_count * 1.36,
    )

    ax.set_title("Cleaned class distribution")

    ax.set_xlabel("Number of observations")

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        fontsize=10,
    )

    ax.grid(axis="y", visible=False)

    save_plot(
        fig,
        "01_class_balance",
    )

    return {
        "majority_class": majority_class,
        "majority_count": majority_count,
        "majority_classifier_accuracy": majority_rate,
    }


# ============================================================
# 10. Outcome histograms with charcoal median keys
# ============================================================

def plot_histograms(X, y):

    masked = mask_values(X)

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(15, 8),
        constrained_layout=True,
    )

    all_medians = {}

    for ax, feature in zip(
        axes.ravel(),
        FEATURES,
    ):

        observed = masked[feature].dropna()

        edges = np.histogram_bin_edges(
            observed,
            bins="auto",
        )

        if len(edges) > 36:

            edges = np.linspace(
                observed.min(),
                observed.max(),
                36,
            )

        all_medians[feature] = {}

        handles = []

        for outcome, linestyle in (
            (0, "--"),
            (1, "-"),
        ):

            values = masked.loc[
                y.eq(outcome),
                feature,
            ].dropna()

            median = values.median()

            all_medians[feature][
                str(outcome)
            ] = median

            ax.hist(
                values,
                bins=edges,
                histtype="step",
                linewidth=1.4,
                color=CHARCOAL,
                linestyle=linestyle,
            )

            # Both median lines are exactly #222222.
            ax.axvline(
                median,
                color="#222222",
                linestyle=linestyle,
                linewidth=1.8,
            )

            # Explicit line handles ensure the legend shows
            # charcoal median lines rather than hist patches.
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color="#222222",
                    linestyle=linestyle,
                    linewidth=1.8,
                    label=(
                        f"{outcome}: median "
                        f"{median:.2f}"
                    ),
                )
            )

        ax.set_title(
            display_name(feature)
        )

        ax.set_ylabel("Count")

        ax.legend(
            handles=handles,
            fontsize=8,
            loc="upper right",
        )

        ax.grid(axis="x", visible=False)

    fig.suptitle(
        "Observed feature distributions by outcome",
        fontsize=15,
    )

    save_plot(
        fig,
        "02_outcome_histograms",
    )

    return all_medians


# ============================================================
# 11. Kendall correlation
# ============================================================

def plot_kendall(X, y):

    correlation = (
        mask_values(X)
        .assign(Outcome=y)
        .corr(method="kendall")
    )

    displayed = correlation.rename(
        columns=DISPLAY_NAMES,
        index=DISPLAY_NAMES,
    )

    upper = np.triu(
        np.ones_like(
            displayed,
            dtype=bool,
        ),
        k=1,
    )

    fig, ax = plt.subplots(
        figsize=(9.5, 8.2),
        constrained_layout=True,
    )

    sns.heatmap(
        displayed,
        mask=upper,
        cmap="Greys",
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={
            "label": "Kendall tau"
        },
        ax=ax,
    )

    ax.set_title(
        "Kendall correlation of observed measurements"
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=40,
        ha="right",
    )

    plt.setp(
        ax.get_yticklabels(),
        rotation=0,
    )

    save_plot(
        fig,
        "03_kendall_lower_triangle",
    )

    return correlation.to_dict()


# ============================================================
# 12. Joint Glucose and BMI positive outcome rates
# ============================================================

GLUCOSE_BINS = [
    -np.inf, 100, 126, 150, np.inf
]

GLUCOSE_LABELS = [
    "<100",
    "100 to <126",
    "126 to <150",
    "150+",
]

BMI_BINS = [
    -np.inf, 18.5, 25, 30, 35, np.inf
]

BMI_LABELS = [
    "<18.5",
    "18.5 to <25",
    "25 to <30",
    "30 to <35",
    "35+",
]


def make_bands(series, bins, labels):

    bands = pd.cut(
        series,
        bins=bins,
        labels=labels,
        right=False,
        include_lowest=True,
    )

    return bands.cat.add_categories([
        "Missing"
    ]).fillna("Missing")


def plot_joint_rates(X, y):

    masked = mask_values(X)

    glucose = make_bands(
        masked["Glucose"],
        GLUCOSE_BINS,
        GLUCOSE_LABELS,
    )

    bmi = make_bands(
        masked["BMI"],
        BMI_BINS,
        BMI_LABELS,
    )

    glucose_groups = (
        GLUCOSE_LABELS + ["Missing"]
    )

    bmi_groups = (
        BMI_LABELS + ["Missing"]
    )

    hatches = [
        "///",
        "\\\\\\",
        "xx",
        "..",
        "++",
        "oo",
    ]

    colours = plt.get_cmap("Greys")(
        np.linspace(
            0.17,
            0.67,
            len(bmi_groups),
        )
    )

    locations = np.arange(
        len(glucose_groups)
    )

    width = 0.125

    records = []

    fig, ax = plt.subplots(
        figsize=(15, 6.5),
        constrained_layout=True,
    )

    for index, bmi_group in enumerate(bmi_groups):

        rates = []
        annotations = []

        for glucose_group in glucose_groups:

            selected = (
                glucose.eq(glucose_group)
                & bmi.eq(bmi_group)
            )

            total = int(selected.sum())

            positive = int(
                y.loc[selected].eq(1).sum()
            )

            rate = divide(
                positive,
                total,
            )

            records.append({
                "glucose_band": glucose_group,
                "bmi_band": bmi_group,
                "observations": total,
                "positive_outcomes": positive,
                "positive_rate": rate,
            })

            if total:

                rates.append(rate * 100)

                annotations.append(
                    f"{rate:.0%}\nn={total}"
                )

            else:

                rates.append(0)

                annotations.append("N/A")

        offset = (
            index - (len(bmi_groups) - 1) / 2
        ) * width

        bars = ax.bar(
            locations + offset,
            rates,
            width=width * 0.92,
            color=colours[index],
            hatch=hatches[index],
            edgecolor=CHARCOAL,
            linewidth=0.8,
            label=bmi_group,
        )

        ax.bar_label(
            bars,
            labels=annotations,
            padding=4,
            fontsize=7,
            rotation=90,
        )

    ax.set_xticks(
        locations,
        glucose_groups,
    )

    ax.set_ylim(0, 123)

    ax.set_xlabel("Glucose band")

    ax.set_ylabel(
        "Positive outcome rate (%)"
    )

    ax.set_title(
        "Positive outcome rates by joint Glucose and BMI bands"
    )

    ax.legend(
        title="BMI band",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3,
        fontsize=10,
    )

    ax.grid(axis="x", visible=False)

    save_plot(
        fig,
        "04_joint_glucose_bmi_positive_rates",
    )

    return records


# ============================================================
# 13. Permanently reserved curve validation
# ============================================================

def build_curves(
    model_name,
    split_name,
    X_main,
    y_main,
    X_curve,
    y_curve,
    default_model,
    tuned_model,
    tuned_parameters,
):

    # The actual main fits already exclude curve validation.
    # Therefore their selected settings can be reused without
    # conducting a second, redundant grid search.
    references = {
        "default": default_model,
        "tuned": tuned_model,
    }

    parameters = {
        "default": {},
        "tuned": tuned_parameters,
    }

    curves = {}

    for variant, reference in references.items():

        reference_count = fitted_count(
            reference,
            model_name,
        )

        counts = sorted(set(
            TREE_COUNTS + [reference_count]
        ))

        points = []

        for count in counts:

            if count == reference_count:

                fitted = reference

            else:

                fitted = create_pipeline(
                    model_name
                )

                fitted.set_params(
                    **parameters[variant]
                )

                fitted.set_params(
                    model__n_estimators=count
                )

                # All curve points use the same main training
                # subset, never the reserved curve rows.
                fitted.fit(
                    X_main,
                    y_main,
                )

            train_probability = (
                fitted.predict_proba(
                    X_main
                )[:, 1]
            )

            curve_probability = (
                fitted.predict_proba(
                    X_curve
                )[:, 1]
            )

            points.append({
                "tree_or_round_count":
                    count,

                "training_roc_auc":
                    roc_auc_score(
                        y_main,
                        train_probability,
                    ),

                "validation_roc_auc":
                    roc_auc_score(
                        y_curve,
                        curve_probability,
                    ),
            })

        reference_point = next(
            point

            for point in points

            if point["tree_or_round_count"]
            == reference_count
        )

        curves[variant] = {
            "parameters":
                describe_forest_parameters(
                    parameters[variant]
                ),

            "reference_tree_or_round_count":
                reference_count,

            "selection_validation_roc_auc":
                reference_point[
                    "validation_roc_auc"
                ],

            "main_training_rows":
                X_main.index.tolist(),

            "reserved_curve_rows":
                X_curve.index.tolist(),

            "points": points,
        }

    plot_curves(
        curves,
        split_name,
        model_name,
    )

    return curves


def plot_curves(curves, split_name, model_name):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.5, 5),
        sharey=True,
        constrained_layout=True,
    )

    for ax, variant in zip(
        axes,
        VARIANTS,
    ):

        info = curves[variant]

        points = pd.DataFrame(
            info["points"]
        )

        counts = points[
            "tree_or_round_count"
        ]

        ax.plot(
            counts,
            points["training_roc_auc"],
            color=DARK_GREY,
            linestyle="--",
            marker="s",
            markersize=4,
            label="Main training",
        )

        ax.plot(
            counts,
            points["validation_roc_auc"],
            color=CHARCOAL,
            marker="o",
            markersize=5,
            label="Reserved validation",
        )

        ax.scatter(
            info["reference_tree_or_round_count"],
            info["selection_validation_roc_auc"],
            s=120,
            facecolors="none",
            edgecolors=CHARCOAL,
            linewidths=1.5,
            zorder=5,
        )

        maximum = int(counts.max())

        ticks = sorted(set(
            [
                tick
                for tick in [1, 25, 50, 75, 100, 150, 200]
                if tick <= maximum
            ]
            + [maximum]
        ))

        ax.set_xticks(ticks)

        padding = max(
            3,
            maximum * 0.04,
        )

        ax.set_xlim(
            1 - padding,
            maximum + padding,
        )

        minimum = min(
            points["training_roc_auc"].min(),
            points["validation_roc_auc"].min(),
        )

        ax.set_ylim(
            max(0, min(0.45, minimum - 0.04)),
            1.04,
        )

        ax.set_xlabel(
            "Number of trees"
            if model_name == "RandomForest"
            else "Number of boosting rounds"
        )

        ax.set_ylabel("ROC AUC")

        ax.set_title(
            variant.capitalize()
        )

        ax.legend(
            loc="lower right",
            fontsize=9,
        )

    fig.suptitle(
        f"{split_name.replace('_', '/')} "
        f"{model_name}: reserved validation",
        fontsize=15,
    )

    save_plot(
        fig,
        f"curves_{split_name}_{model_name}",
    )


# ============================================================
# 14. Ten metrics and confusion matrices
# ============================================================

def metrics(y, prediction, probability):

    tn, fp, fn, tp = confusion_matrix(
        y,
        prediction,
        labels=[0, 1],
    ).ravel()

    return {
        "roc_auc":
            roc_auc_score(y, probability),

        "specificity":
            divide(tn, tn + fp),

        "accuracy":
            accuracy_score(y, prediction),

        "balanced_accuracy":
            balanced_accuracy_score(y, prediction),

        "precision":
            precision_score(
                y,
                prediction,
                zero_division=0,
            ),

        "recall":
            recall_score(
                y,
                prediction,
                zero_division=0,
            ),

        "f1":
            f1_score(
                y,
                prediction,
                zero_division=0,
            ),

        "npv":
            divide(tn, tn + fn),

        "mcc":
            matthews_corrcoef(
                y,
                prediction,
            ),

        "log_loss":
            log_loss(
                y,
                probability,
                labels=[0, 1],
            ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def plot_confusion(
    y,
    prediction,
    split_name,
    model_name,
    variant,
):

    cm = confusion_matrix(
        y,
        prediction,
        labels=[0, 1],
    )

    fig, ax = plt.subplots(
        figsize=(5.2, 4.8),
        constrained_layout=True,
    )

    sns.heatmap(
        cm,
        cmap="Greys",
        annot=True,
        fmt="d",
        square=True,
        cbar=False,
        linewidths=1,
        linecolor="white",
        xticklabels=[0, 1],
        yticklabels=[0, 1],
        annot_kws={"fontsize": 17},
        ax=ax,
    )

    ax.set_xlabel("Predicted")

    ax.set_ylabel("Actual")

    ax.set_title(
        f"{split_name.replace('_', '/')} "
        f"{model_name}\n"
        f"{variant.capitalize()}"
    )

    plt.setp(
        ax.get_yticklabels(),
        rotation=0,
    )

    save_plot(
        fig,
        f"confusion_{split_name}_{model_name}_{variant}",
    )


# ============================================================
# 15. Named feature importance
# ============================================================

def calculate_importances(pipeline, X, y):

    model = pipeline.named_steps["model"]

    transformed = pipeline.named_steps[
        "prep"
    ].transform(X)

    permutation = permutation_importance(
        model,
        transformed,
        y,
        scoring="roc_auc",
        n_repeats=10,
        random_state=SEED,
        n_jobs=1,
    )

    return {
        "native": dict(zip(
            MODEL_FEATURES,
            model.feature_importances_,
        )),

        "permutation_roc_auc": {
            feature: {
                "mean": mean,
                "std": std,
            }

            for feature, mean, std in zip(
                MODEL_FEATURES,
                permutation.importances_mean,
                permutation.importances_std,
            )
        },
    }


def plot_importances(
    default,
    tuned,
    split_name,
    model_name,
):

    default = default["permutation_roc_auc"]

    tuned = tuned["permutation_roc_auc"]

    order = sorted(
        MODEL_FEATURES,

        key=lambda name: (
            default[name]["mean"]
            + tuned[name]["mean"]
        ) / 2,
    )

    positions = np.arange(
        len(order)
    )

    fig, ax = plt.subplots(
        figsize=(10, 8),
        constrained_layout=True,
    )

    for label, values, colour, offset in (
        ("Default", default, LIGHT_GREY, -0.18),
        ("Tuned", tuned, DARK_GREY, 0.18),
    ):

        ax.barh(
            positions + offset,

            [
                values[name]["mean"]
                for name in order
            ],

            xerr=[
                values[name]["std"]
                for name in order
            ],

            height=0.32,
            color=colour,
            edgecolor=CHARCOAL,
            label=label,

            error_kw={
                "ecolor": CHARCOAL,
                "capsize": 2,
            },
        )

    ax.axvline(
        0,
        color=CHARCOAL,
        linewidth=0.8,
    )

    ax.set_yticks(
        positions,
        [
            display_name(name)
            for name in order
        ],
    )

    ax.set_xlabel(
        "Decrease in held out ROC AUC"
    )

    ax.set_title(
        f"{split_name.replace('_', '/')} "
        f"{model_name}: permutation importance"
    )

    ax.legend(loc="lower right")

    ax.grid(axis="y", visible=False)

    save_plot(
        fig,
        f"importance_{split_name}_{model_name}",
    )


# ============================================================
# 16. Age error analysis
# ============================================================

def age_buckets(X):

    age = mask_values(X)["Age"]

    categories = pd.cut(
        age,
        bins=[18, 30, 40, 50, 60, 70, 101],
        labels=AGE_GROUPS[:-1],
        right=False,
        include_lowest=True,
    )

    return categories.cat.add_categories([
        AGE_MISSING_LABEL
    ]).fillna(
        AGE_MISSING_LABEL
    )


def age_errors(X, y, prediction):

    groups = age_buckets(X)

    errors = pd.Series(
        prediction != y.to_numpy(),
        index=y.index,
    )

    records = []

    for group in AGE_GROUPS:

        selected = groups.eq(group)

        total = int(
            selected.sum()
        )

        count = int(
            errors.loc[selected].sum()
        )

        records.append({
            "age_group": group,
            "observations": total,
            "errors": count,
            "error_rate": divide(count, total),
        })

    return records


def plot_age_errors(records, featured):

    heights = []

    labels = []

    for record in records:

        total = record["observations"]

        if total:

            rate = record["error_rate"]

            heights.append(rate * 100)

            labels.append(
                f"{rate:.1%}\n"
                f"{record['errors']}/{total}"
            )

        else:

            heights.append(0)

            labels.append("N/A\nn=0")

    fig, ax = plt.subplots(
        figsize=(11.5, 5.6),
        constrained_layout=True,
    )

    bars = ax.bar(
        np.arange(len(records)),
        heights,
        color=LIGHT_GREY,
        edgecolor=CHARCOAL,
        width=0.65,
    )

    bars[-1].set_hatch("///")

    bars[-1].set_facecolor("white")

    ax.bar_label(
        bars,
        labels=labels,
        padding=5,
        fontsize=9,
    )

    ax.set_xticks(
        np.arange(len(records)),
        AGE_GROUPS,
        rotation=25,
        ha="right",
    )

    ax.set_ylim(0, 118)

    ax.set_ylabel(
        "Misclassification rate (%)"
    )

    ax.set_title(
        "Featured model errors by Age\n"
        f"65/35 {featured['model']} "
        f"{featured['variant']}"
    )

    ax.grid(axis="x", visible=False)

    save_plot(
        fig,
        "featured_model_age_errors",
    )


# ============================================================
# 17. Outer test evaluation
# ============================================================

def evaluate(
    pipeline,
    X_test,
    y_test,
    split_name,
    model_name,
    variant,
):

    prediction = pipeline.predict(
        X_test
    )

    probability = pipeline.predict_proba(
        X_test
    )[:, 1]

    plot_confusion(
        y_test,
        prediction,
        split_name,
        model_name,
        variant,
    )

    groups = age_buckets(
        X_test
    )

    predictions = [
        {
            "excel_row": row,
            "actual": actual,
            "predicted": predicted,
            "positive_probability": prob,
            "age_group": group,
        }

        for row, actual, predicted, prob, group in zip(
            X_test.index,
            y_test,
            prediction,
            probability,
            groups,
        )
    ]

    return {
        "metrics":
            metrics(
                y_test,
                prediction,
                probability,
            ),

        "resolved_parameters":
            resolved_parameters(
                pipeline,
                model_name,
            ),

        "feature_importances":
            calculate_importances(
                pipeline,
                X_test,
                y_test,
            ),

        "age_errors":
            age_errors(
                X_test,
                y_test,
                prediction,
            ),

        "predictions":
            predictions,
    }


# ============================================================
# 18. Main experiment
# ============================================================

def main():

    configure_plots()

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    workbook = find_workbook()

    data, cleaning = read_workbook(
        workbook
    )

    X = data[FEATURES].copy()

    y = data[TARGET].copy()

    cleaning["missing_after_masking"] = (
        mask_values(X)
        .isna()
        .sum()
        .to_dict()
    )

    # Preserve the original split memberships.
    partitions = make_partitions(X, y)

    # Audit actual rows before fitting any model.
    partition_audit, cv_indices = audit_partitions(
        partitions,
        X,
    )

    summary = {
        "settings": {
            "seed": SEED,
            "workers": 1,
            "native_threads": 1,
            "cross_validation_folds": N_FOLDS,
            "shuffle": True,
            "refit_metric": "roc_auc",
            "image_dpi": DPI,
            "class_weighting": "Disabled",
            "resampling": "Disabled",

            "reserved_curve_fraction":
                CURVE_FRACTION,

            "reserved_curves_excluded_from_main_fits":
                True,

            "featured_selection_split":
                "65_35",

            "python_version":
                sys.version.split()[0],

            "sklearn_version":
                sklearn.__version__,

            "xgboost_version":
                xgboost.__version__,
        },

        "cleaning":
            cleaning,

        "partition_audit":
            partition_audit,

        "cross_cut_exposure":
            partition_audit["cross_cut_exposure"],

        "parameter_grids": {
            "RandomForest": {
                **GRIDS["RandomForest"],
                "model__max_depth": [
                    5,
                    "Unbounded",
                ],
            },

            "XGBoost":
                GRIDS["XGBoost"],
        },

        "splits": {},
    }

    fitted_models = {}

    ranking = []

    # --------------------------------------------------------
    # Stage 1: main training and reserved curve validation
    # --------------------------------------------------------

    for split_name, partition in partitions.items():

        X_main, y_main = partition[
            "main_training"
        ]

        X_curve, y_curve = partition[
            "curve_validation"
        ]

        X_test, y_test = partition[
            "outer_test"
        ]

        folds = cv_indices[
            split_name
        ]

        split_result = {
            "partitions": {
                name: {
                    "excel_rows":
                        values[0].index.tolist(),

                    "class_balance":
                        balance(values[1]),

                    "missing_counts":
                        mask_values(values[0])
                        .isna()
                        .sum()
                        .to_dict(),
                }

                for name, values in partition.items()
            },

            "models": {},
        }

        summary["splits"][
            split_name
        ] = split_result

        for model_name in MODELS:

            print(
                f"Fitting {split_name} "
                f"{model_name} on "
                f"{len(X_main)} main training rows",
                flush=True,
            )

            default, default_info = fit_default(
                model_name,
                X_main,
                y_main,
                folds,
            )

            tuned, tuned_parameters, tuned_info = (
                fit_tuned(
                    model_name,
                    X_main,
                    y_main,
                    folds,
                )
            )

            curves = build_curves(
                model_name,
                split_name,
                X_main,
                y_main,
                X_curve,
                y_curve,
                default,
                tuned,
                tuned_parameters,
            )

            split_result["models"][model_name] = {
                "default": {
                    **default_info,

                    "reserved_curve":
                        curves["default"],
                },

                "tuned": {
                    "grid_search":
                        tuned_info,

                    "reserved_curve":
                        curves["tuned"],
                },
            }

            fitted_models[
                (
                    split_name,
                    model_name,
                    "default",
                )
            ] = default

            fitted_models[
                (
                    split_name,
                    model_name,
                    "tuned",
                )
            ] = tuned

            # The 78/22 curve results never enter the ranking.
            if split_name == "65_35":

                for variant in VARIANTS:

                    info = curves[variant]

                    ranking.append({
                        "split": split_name,
                        "model": model_name,
                        "variant": variant,

                        "validation_roc_auc":
                            info[
                                "selection_validation_roc_auc"
                            ],

                        "reference_tree_or_round_count":
                            info[
                                "reference_tree_or_round_count"
                            ],
                    })

    # --------------------------------------------------------
    # Stage 2: select the featured model using only 65/35
    # --------------------------------------------------------

    assert len(ranking) == 4

    assert all(
        candidate["split"] == "65_35"
        for candidate in ranking
    )

    assert not partition_audit[
        "featured_ranking_has_outer_test_exposure"
    ]

    ranking.sort(
        key=lambda item: (
            -item["validation_roc_auc"],
            item["model"],
            item["variant"],
        )
    )

    featured = ranking[0].copy()

    featured.update({
        "selection_rule": (
            "Highest reserved 65/35 validation ROC AUC "
            "at the reference fitted tree or round count"
        ),

        "ranking": ranking,

        "candidate_count": 4,

        "outer_test_used_for_selection": False,

        "78_22_curves_used_for_selection": False,

        "reserved_curve_rows_used_in_main_fit": False,
    })

    summary["featured_model"] = featured

    print(
        "\nFeatured model selected before outer evaluation:",
        featured["model"],
        featured["variant"],
        f"ROC AUC {featured['validation_roc_auc']:.4f}",
    )

    # --------------------------------------------------------
    # Stage 3: final outer test evaluation
    # --------------------------------------------------------

    comparisons = []

    confusion_count = 0

    for split_name, partition in partitions.items():

        X_test, y_test = partition[
            "outer_test"
        ]

        for model_name in MODELS:

            family_importances = {}

            for variant in VARIANTS:

                key = (
                    split_name,
                    model_name,
                    variant,
                )

                evaluated = evaluate(
                    fitted_models[key],
                    X_test,
                    y_test,
                    split_name,
                    model_name,
                    variant,
                )

                summary["splits"][
                    split_name
                ]["models"][
                    model_name
                ][variant].update(
                    evaluated
                )

                comparisons.append({
                    "split": split_name,
                    "model": model_name,
                    "variant": variant,
                    **evaluated["metrics"],
                })

                family_importances[variant] = (
                    evaluated["feature_importances"]
                )

                confusion_count += 1

                if key == (
                    featured["split"],
                    featured["model"],
                    featured["variant"],
                ):

                    featured["outer_test_metrics"] = (
                        evaluated["metrics"]
                    )

                    featured["age_errors"] = (
                        evaluated["age_errors"]
                    )

                    plot_age_errors(
                        evaluated["age_errors"],
                        featured,
                    )

            plot_importances(
                family_importances["default"],
                family_importances["tuned"],
                split_name,
                model_name,
            )

    assert len(comparisons) == 8

    assert confusion_count == 8

    # --------------------------------------------------------
    # Stage 4: full dataset descriptive figures
    # --------------------------------------------------------

    # Generate after model selection and evaluation so that
    # full dataset outcome graphics cannot inform the ranking.
    summary["exploratory_analysis"] = {
        "majority_baseline":
            plot_class_balance(y),

        "outcome_medians":
            plot_histograms(X, y),

        "kendall_correlations":
            plot_kendall(X, y),

        "joint_glucose_bmi_rates":
            plot_joint_rates(X, y),

        "used_for_model_selection":
            False,
    }

    summary["model_comparison"] = comparisons

    summary["interpretation"] = (
        "Reserved curve validation and outer test rows "
        "are excluded from their own cut's main fits and "
        "cross validation folds. The two cuts nevertheless "
        "share rows across training, validation and testing. "
        "The featured model ranking uses the 65/35 procedure "
        "only and has no row exposure to either outer test."
    )

    summary["output_checks"] = {
        "evaluated_models":
            len(comparisons),

        "individual_confusion_matrices":
            confusion_count,

        "within_cut_main_curve_overlap":
            False,

        "within_cut_cv_curve_overlap":
            False,

        "featured_ranking_outer_test_exposure":
            False,

        "cross_cut_exposure":
            partition_audit["cross_cut_exposure"],

        "strict_json":
            True,

        "nonfinite_numbers_as_null":
            True,
    }

    write_json(summary)

    print("\nFinal held out model comparison")

    print(
        pd.DataFrame(comparisons)
        .round(4)
        .to_string(index=False)
    )

    print("\nInvalid Age row membership")

    for record in partition_audit[
        "invalid_age_row_membership"
    ]:

        print(record)

    print("\nCross cut exposure details")

    for name, information in partition_audit[
        "cross_cut_exposure_details"
    ].items():

        print(
            name,
            information["shared_row_count"],
        )

    print(
        "\nCross cut exposure:",
        partition_audit["cross_cut_exposure"],
    )

    print(
        "Featured ranking outer test exposure:",
        partition_audit[
            "featured_ranking_has_outer_test_exposure"
        ],
    )

    print("\nSaved figures/")

    print("Saved results_summary.json")


if __name__ == "__main__":

    warnings.simplefilter(
        "default",
        ConvergenceWarning,
    )

    with threadpool_limits(limits=1):

        main()
