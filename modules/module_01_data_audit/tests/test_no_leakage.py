"""Verify that preprocessing learns from each training fold only."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline

MODULE_SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(MODULE_SRC))
from preprocessing import (
    NOMINAL_NO_FEATURE,
    NUMERIC_ORDINAL,
    ORDINAL_CATEGORIES,
    ORDINAL_NO_FEATURE,
    StructuralCategoryResolver,
    build_preprocessor,
)


class FitRowRecorder(BaseEstimator, TransformerMixin):
    """Record the row labels passed to the wrapped preprocessor's fit."""

    fitted_indices: ClassVar[list[tuple[int, ...]]] = []

    def __init__(self, transformer):
        self.transformer = transformer

    def fit(self, X, y=None):
        type(self).fitted_indices.append(tuple(X.index))
        self.transformer_ = clone(self.transformer).fit(X, y)
        return self

    def transform(self, X):
        return self.transformer_.transform(X)


def test_preprocessor_is_fitted_only_on_training_rows_in_each_fold():
    X = pd.DataFrame(
        {
            "LotArea": np.arange(100, 1600, 100),
            "OverallQual": [3, 4, 5, 6, 7] * 3,
            "Neighborhood": ["NAmes", "CollgCr", "OldTown"] * 5,
            "LotShape": ["Reg", "IR1", "IR2"] * 5,
            "MasVnrType": ["None", "BrkFace", "Stone"] * 5,
        },
        index=pd.Index(range(100, 115), name="row_id"),
    )
    y = np.arange(len(X), dtype=float)
    splitter = KFold(n_splits=5, shuffle=True, random_state=17)
    expected_training_rows = {
        frozenset(X.iloc[train_indices].index)
        for train_indices, _ in splitter.split(X)
    }
    FitRowRecorder.fitted_indices = []
    model = Pipeline(
        steps=[
            ("preprocessor", FitRowRecorder(build_preprocessor(X))),
            ("regressor", DummyRegressor()),
        ]
    )

    cross_validate(
        model,
        X,
        y,
        cv=splitter,
        scoring="neg_mean_absolute_error",
        error_score="raise",
    )

    fitted_training_rows = {
        frozenset(indices) for indices in FitRowRecorder.fitted_indices
    }
    assert fitted_training_rows == expected_training_rows
    assert len(FitRowRecorder.fitted_indices) == splitter.get_n_splits()


def test_encoding_decisions_documentation_matches_preprocessor():
    reports = Path(__file__).resolve().parents[1] / "reports"
    decisions = pd.read_csv(
        reports / "feature_encoding_decisions.csv",
        keep_default_na=False,
    ).set_index("feature")
    feature_dictionary = pd.read_csv(
        reports / "feature_data_dictionary.csv",
        keep_default_na=False,
    )
    categorical_features = set(
        feature_dictionary.loc[
            feature_dictionary["semantic_type"].isin(
                ["Nominal categorical", "Ordinal categorical"]
            ),
            "feature",
        ]
    )

    assert set(decisions.index) == categorical_features
    required_columns = {
        "meaning",
        "documented_categories",
        "observed_training_categories",
        "natural_order",
        "selected_encoding",
        "exact_order",
        "reason",
    }
    assert required_columns.issubset(decisions.columns)
    assert decisions[list(required_columns)].apply(
        lambda column: column.str.strip().ne("")
    ).all().all()
    assert set(ORDINAL_NO_FEATURE).issubset(ORDINAL_CATEGORIES)
    assert set(ORDINAL_NO_FEATURE).isdisjoint(NOMINAL_NO_FEATURE)

    for feature, categories in ORDINAL_CATEGORIES.items():
        decision = decisions.loc[feature]
        assert decision["selected_encoding"] == "Ordinal"
        assert decision["exact_order"] == " < ".join(categories)

    numeric_order = " < ".join(str(value) for value in range(1, 11))
    for feature in NUMERIC_ORDINAL:
        decision = decisions.loc[feature]
        assert decision["selected_encoding"] == "Ordinal (native numeric)"
        assert decision["exact_order"] == numeric_order

    one_hot_features = categorical_features - set(ORDINAL_CATEGORIES) - set(
        NUMERIC_ORDINAL
    )
    for feature in one_hot_features:
        decision = decisions.loc[feature]
        assert decision["selected_encoding"] == "One-Hot"
        assert decision["exact_order"] == "Not applicable; no order imposed"

    report = (reports / "data_audit.md").read_text(encoding="utf-8")
    assert "## Feature-by-feature encoding decisions" in report
    for feature in categorical_features:
        assert f"| {feature} |" in report


def test_basement_finish_types_use_documented_ordinal_order():
    levels = ["Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"]
    X = pd.DataFrame(
        {
            "BsmtFinType1": [*levels, np.nan],
            "BsmtFinType2": [*levels, np.nan],
            "TotalBsmtSF": [100, 200, 300, 400, 500, 600, 0],
        }
    )
    preprocessor = build_preprocessor(X).fit(X)
    ordinal_none = preprocessor.named_steps["features"].named_transformers_[
        "ordinal_none"
    ]
    encoder = ordinal_none.named_steps["encoder"]
    ordinal_features = [
        name
        for name in ORDINAL_CATEGORIES
        if name in X.columns and name in ORDINAL_NO_FEATURE
    ]

    assert ordinal_features == ["BsmtFinType1", "BsmtFinType2"]
    assert [list(categories) for categories in encoder.categories_] == [
        ORDINAL_CATEGORIES[name] for name in ordinal_features
    ]


def test_structural_missing_values_use_related_features():
    X = pd.DataFrame(
        {
            "MasVnrType": ["BrkFace", "Stone", "BrkFace", np.nan, np.nan, np.nan],
            "MasVnrArea": [100, 50, 80, 0, 120, np.nan],
            "BsmtExposure": ["Av", "Gd", "No", np.nan, np.nan, np.nan],
            "BsmtFinType2": ["Rec", "GLQ", "Rec", np.nan, np.nan, np.nan],
            "TotalBsmtSF": [900, 1000, 800, 0, 800, 0],
        }
    )

    resolver = StructuralCategoryResolver().fit(X)
    resolved = resolver.transform(X)

    assert resolved["MasVnrType"].iloc[3:].tolist() == [
        "None",
        "BrkFace",
        "BrkFace",
    ]
    assert resolved["BsmtExposure"].iloc[3:].tolist() == ["None", "Av", "None"]
    assert resolved["BsmtFinType2"].iloc[3:].tolist() == ["None", "Rec", "None"]
