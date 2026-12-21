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
from preprocessing import StructuralCategoryResolver, build_preprocessor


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
