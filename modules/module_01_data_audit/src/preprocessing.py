"""Leak-free preprocessing for the Ames housing features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PowerTransformer, StandardScaler

ORDINAL_CATEGORIES = {
    "LotShape": ["Reg", "IR1", "IR2", "IR3"],
    "Utilities": ["ELO", "NoSeWa", "NoSewr", "AllPub"],
    "LandSlope": ["Gtl", "Mod", "Sev"],
    "ExterQual": ["Po", "Fa", "TA", "Gd", "Ex"],
    "ExterCond": ["Po", "Fa", "TA", "Gd", "Ex"],
    "BsmtQual": ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "BsmtCond": ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "BsmtExposure": ["None", "No", "Mn", "Av", "Gd"],
    "BsmtFinType1": ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "BsmtFinType2": ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "HeatingQC": ["Po", "Fa", "TA", "Gd", "Ex"],
    "CentralAir": ["N", "Y"],
    "KitchenQual": ["Po", "Fa", "TA", "Gd", "Ex"],
    "Functional": ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"],
    "FireplaceQu": ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "GarageFinish": ["None", "Unf", "RFn", "Fin"],
    "GarageQual": ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "GarageCond": ["None", "Po", "Fa", "TA", "Gd", "Ex"],
    "PavedDrive": ["N", "P", "Y"],
    "PoolQC": ["None", "Fa", "TA", "Gd", "Ex"],
}

ORDINAL_NO_FEATURE = {
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "FireplaceQu",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "PoolQC",
}

NOMINAL_NO_FEATURE = {
    "Alley",
    "Fence",
    "GarageType",
    "MasVnrType",
    "MiscFeature",
}
NUMERIC_NO_FEATURE = {"GarageYrBlt"}
NUMERIC_ORDINAL = {"OverallQual", "OverallCond"}
NOMINAL_NUMERIC_CODES = {"MSSubClass", "MoSold"}
IDENTIFIER_COLUMNS = {"Id"}
TARGET_COLUMN = "SalePrice"
STRUCTURAL_CATEGORY_EVIDENCE = {
    "MasVnrType": "MasVnrArea",
    "BsmtExposure": "TotalBsmtSF",
    "BsmtFinType2": "TotalBsmtSF",
}


class StructuralCategoryResolver(BaseEstimator, TransformerMixin):
    """Distinguish absent features from unknown categories using related fields."""

    def fit(self, X: pd.DataFrame, y=None) -> StructuralCategoryResolver:
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.unknown_modes_ = {}
        for column in STRUCTURAL_CATEGORY_EVIDENCE:
            if column not in X.columns:
                continue
            modes = X[column].dropna().mode()
            if modes.empty:
                raise ValueError(f"Cannot find a training value to impute {column}.")
            self.unknown_modes_[column] = modes.iloc[0]
        return self

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if input_features is None:
            return self.feature_names_in_
        return np.asarray(input_features, dtype=object)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        resolved = X.copy()
        for column, evidence_column in STRUCTURAL_CATEGORY_EVIDENCE.items():
            if column not in resolved.columns:
                continue

            missing = resolved[column].isna()
            if evidence_column in resolved.columns:
                absent = missing & resolved[evidence_column].eq(0)
            else:
                absent = pd.Series(False, index=resolved.index)
            unknown = missing & ~absent
            resolved.loc[absent, column] = "None"
            resolved.loc[unknown, column] = self.unknown_modes_[column]
        return resolved


def _numeric_pipeline(imputer: SimpleImputer) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", imputer),
            ("skew", PowerTransformer(method="yeo-johnson", standardize=False)),
            ("scaler", StandardScaler()),
        ]
    )


def build_preprocessor(X: pd.DataFrame) -> Pipeline:
    """Build a feature-aware transformer; call ``fit`` on training data only.

    Missing object values known to mean an absent feature become the explicit
    category ``None``. Other missing categories use the training-fold mode.
    Numerical skew correction and scaling learn their parameters only in fit.
    """
    if TARGET_COLUMN in X.columns:
        raise ValueError(f"{TARGET_COLUMN} is the target and must not be in X.")

    identifier_columns = [name for name in IDENTIFIER_COLUMNS if name in X.columns]
    feature_columns = [name for name in X.columns if name not in identifier_columns]
    if not feature_columns:
        raise ValueError("X must contain at least one predictor column.")

    ordinal_features = [name for name in ORDINAL_CATEGORIES if name in feature_columns]
    numeric_ordinal = [
        name for name in NUMERIC_ORDINAL if name in feature_columns
    ]
    numeric_codes = [
        name for name in NOMINAL_NUMERIC_CODES if name in feature_columns
    ]
    categorical = list(
        X[feature_columns].select_dtypes(
            include=["object", "str", "category"]
        ).columns
    )
    categorical_features = list(dict.fromkeys(categorical + numeric_codes))
    nominal_features = [
        name for name in categorical_features if name not in ordinal_features
    ]
    numeric_features = [
        name
        for name in X[feature_columns].select_dtypes(include="number").columns
        if name not in numeric_ordinal and name not in numeric_codes
    ]

    transformers = []

    ordinary_numeric = [
        name for name in numeric_features if name not in NUMERIC_NO_FEATURE
    ]
    structural_numeric = [
        name for name in numeric_features if name in NUMERIC_NO_FEATURE
    ]
    if ordinary_numeric:
        transformers.append(
            (
                "numeric",
                _numeric_pipeline(SimpleImputer(strategy="median")),
                ordinary_numeric,
            )
        )
    if structural_numeric:
        transformers.append(
            (
                "numeric_none",
                _numeric_pipeline(
                    SimpleImputer(strategy="constant", fill_value=0)
                ),
                structural_numeric,
            )
        )
    if numeric_ordinal:
        transformers.append(
            (
                "numeric_ordinal",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_ordinal,
            )
        )

    ordinal_absent = [
        name for name in ordinal_features if name in ORDINAL_NO_FEATURE
    ]
    ordinal_regular = [
        name for name in ordinal_features if name not in ORDINAL_NO_FEATURE
    ]
    if ordinal_absent:
        transformers.append(
            (
                "ordinal_none",
                Pipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(strategy="constant", fill_value="None"),
                        ),
                        (
                            "encoder",
                            OrdinalEncoder(
                                categories=[ORDINAL_CATEGORIES[name] for name in ordinal_absent],
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                        ("scaler", StandardScaler()),
                    ]
                ),
                ordinal_absent,
            )
        )
    if ordinal_regular:
        transformers.append(
            (
                "ordinal",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OrdinalEncoder(
                                categories=[ORDINAL_CATEGORIES[name] for name in ordinal_regular],
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                        ("scaler", StandardScaler()),
                    ]
                ),
                ordinal_regular,
            )
        )

    nominal_absent = [
        name for name in nominal_features if name in NOMINAL_NO_FEATURE
    ]
    nominal_regular = [
        name for name in nominal_features if name not in NOMINAL_NO_FEATURE
    ]
    if nominal_absent:
        transformers.append(
            (
                "nominal_none",
                Pipeline(
                    steps=[
                        (
                            "imputer",
                            SimpleImputer(strategy="constant", fill_value="None"),
                        ),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore"),
                        ),
                    ]
                ),
                nominal_absent,
            )
        )
    if nominal_regular:
        transformers.append(
            (
                "nominal",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore"),
                        ),
                    ]
                ),
                nominal_regular,
            )
        )
    if not transformers:
        raise ValueError("No supported feature columns were found in X.")

    return Pipeline(
        steps=[
            ("structural_missing", StructuralCategoryResolver()),
            (
                "features",
                ColumnTransformer(
                    transformers=transformers,
                    remainder="drop",
                    verbose_feature_names_out=True,
                ),
            )
        ]
    )
