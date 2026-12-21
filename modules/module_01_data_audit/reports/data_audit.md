# Data Audit Report

## Dataset

- Training shape: 1460 rows x 81 columns.
- Test shape: 1459 rows x 80 columns.
- The target is `SalePrice`; `Id` is an identifier and excluded from predictors.
- Source dictionary: `data/raw/data_description.txt`.

## Feature dictionary

`pandas_dtype` is the CSV-imported storage type; `semantic_type` is the analysis role. Missing percentages use all 1460 labeled training rows as the denominator. A column with no observed missing values is not evidence that future inputs cannot be missing.

| feature | pandas_dtype | semantic_type | missing_count | missing_percent | missing_meaning |
| --- | --- | --- | --- | --- | --- |
| Id | int64 | Identifier | 0 | 0.0 | No missing values observed |
| MSSubClass | int64 | Nominal categorical | 0 | 0.0 | No missing values observed |
| MSZoning | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| LotFrontage | float64 | Numeric measure/count/year | 259 | 17.74 | Unknown/unrecorded; impute from the training fold |
| LotArea | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| Street | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| Alley | str | Nominal categorical | 1369 | 93.77 | None (no alley access) |
| LotShape | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| LandContour | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| Utilities | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| LotConfig | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| LandSlope | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| Neighborhood | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| Condition1 | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| Condition2 | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| BldgType | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| HouseStyle | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| OverallQual | int64 | Ordinal categorical | 0 | 0.0 | No missing values observed |
| OverallCond | int64 | Ordinal categorical | 0 | 0.0 | No missing values observed |
| YearBuilt | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| YearRemodAdd | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| RoofStyle | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| RoofMatl | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| Exterior1st | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| Exterior2nd | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| MasVnrType | str | Nominal categorical | 872 | 59.73 | Mixed: zero veneer area means none; positive or missing area leaves type unknown |
| MasVnrArea | float64 | Numeric measure/count/year | 8 | 0.55 | Unknown/unrecorded; impute from the training fold |
| ExterQual | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| ExterCond | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| Foundation | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| BsmtQual | str | Ordinal categorical | 37 | 2.53 | None (no basement) |
| BsmtCond | str | Ordinal categorical | 37 | 2.53 | None (no basement) |
| BsmtExposure | str | Ordinal categorical | 38 | 2.6 | Mixed: 37 rows have no basement; one basement row has unknown exposure |
| BsmtFinType1 | str | Nominal categorical | 37 | 2.53 | None (no basement) |
| BsmtFinSF1 | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| BsmtFinType2 | str | Nominal categorical | 38 | 2.6 | Mixed: 37 rows have no basement; one basement row has unknown type |
| BsmtFinSF2 | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| BsmtUnfSF | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| TotalBsmtSF | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| Heating | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| HeatingQC | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| CentralAir | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| Electrical | str | Nominal categorical | 1 | 0.07 | Unknown/unrecorded; impute from the training fold |
| 1stFlrSF | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| 2ndFlrSF | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| LowQualFinSF | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| GrLivArea | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| BsmtFullBath | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| BsmtHalfBath | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| FullBath | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| HalfBath | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| BedroomAbvGr | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| KitchenAbvGr | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| KitchenQual | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| TotRmsAbvGrd | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| Functional | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| Fireplaces | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| FireplaceQu | str | Ordinal categorical | 690 | 47.26 | None (no fireplace) |
| GarageType | str | Nominal categorical | 81 | 5.55 | None (no garage) |
| GarageYrBlt | float64 | Numeric measure/count/year | 81 | 5.55 | None (no garage; missing rows have no GarageType) |
| GarageFinish | str | Ordinal categorical | 81 | 5.55 | None (no garage) |
| GarageCars | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| GarageArea | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| GarageQual | str | Ordinal categorical | 81 | 5.55 | None (no garage) |
| GarageCond | str | Ordinal categorical | 81 | 5.55 | None (no garage) |
| PavedDrive | str | Ordinal categorical | 0 | 0.0 | No missing values observed |
| WoodDeckSF | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| OpenPorchSF | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| EnclosedPorch | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| 3SsnPorch | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| ScreenPorch | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| PoolArea | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| PoolQC | str | Ordinal categorical | 1453 | 99.52 | None (no pool) |
| Fence | str | Nominal categorical | 1179 | 80.75 | None (no fence) |
| MiscFeature | str | Nominal categorical | 1406 | 96.3 | None (no miscellaneous feature) |
| MiscVal | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| MoSold | int64 | Nominal categorical | 0 | 0.0 | No missing values observed |
| YrSold | int64 | Numeric measure/count/year | 0 | 0.0 | No missing values observed |
| SaleType | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| SaleCondition | str | Nominal categorical | 0 | 0.0 | No missing values observed |
| SalePrice | int64 | Target (numeric) | 0 | 0.0 | No missing values observed |

## Missingness review

The source data show why a single blanket `None` rule would be unsafe. For `MasVnrType`, 859 missing rows have zero veneer area, 5 have positive area, and 8 have missing area; only zero area is treated as no veneer. `MasVnrArea` itself is unknown when missing and is median-imputed. For `BsmtExposure` and `BsmtFinType2`, 37 missing rows have no basement, while one row in each field has a basement and an unknown category. The pipeline maps the former to `None` and imputes the latter from the training-fold mode. The 81 missing `GarageYrBlt` values match missing `GarageType`, with zero garage cars and area, so they mean no garage. `LotFrontage` and the single missing `Electrical` value are unknown/unrecorded. See `feature_data_dictionary.csv` for every field's observed missing count, percentage, and classification.

## Outlier investigation

The notebook flags records above 4,000 square feet of above-grade living area for review. The threshold is a transparent screening choice, not a fitted cutoff.

| Id | GrLivArea | SalePrice | review_note |
| --- | --- | --- | --- |
| 692 | 4316 | 755000 | Large area / high sale price: review; retain |
| 1183 | 4476 | 745000 | Large area / high sale price: review; retain |
| 524 | 4676 | 184750 | Large area / comparatively low sale price: investigate; retain |
| 1299 | 5642 | 160000 | Large area / comparatively low sale price: investigate; retain |

**Decision:** retain the flagged observations in the source/training data. The two large-area, lower-price sales merit a sensitivity check in later model evaluation, but the supplied files do not prove they are erroneous. Do not remove rows solely to improve validation scores, and do not use test-set outcomes to decide exclusions.

## Pipeline choices

- **Numeric unknowns:** median imputation fitted on the training partition.
- **Known numeric structural absences:** zero imputation for `GarageYrBlt` (no garage). Missing `MasVnrArea` is not assumed to be zero and uses the training-fold median.
- **Ordered categories:** explicit, documented level order with `OrdinalEncoder`; known absent-feature levels are `None` and rank below a present feature. Unexpected validation categories map to `-1`.
- **Nominal categories:** `OneHotEncoder(handle_unknown="ignore")`; no arbitrary order is imposed. Structural absences become a `None` level. Other missing categories use the training-fold mode.
- **Skew correction and scaling:** Yeo-Johnson `PowerTransformer` followed by `StandardScaler` for numeric measures/counts; quality/condition ordinals are scaled without skew correction. Both transformations learn parameters only in `fit`.
- **Conditional absence:** `MasVnrType`, `BsmtExposure`, and `BsmtFinType2` use related area fields to distinguish no feature from unknown category; unknown values use a training-fold mode.
- **Leakage safeguard:** keep all preprocessing inside the estimator passed to cross-validation. `modules/module_01_data_audit/tests/test_no_leakage.py` checks that the actual preprocessor sees only each training fold's row indices.

No regression model is trained and no predictions or model-performance results are reported here.
