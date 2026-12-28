# MODULE 2 TECHNICAL SUMMARY FOR MODULE 3 INTEGRATION

## Purpose

This document records the implementation that is actually present in Module 2. It identifies reusable components for Module 3 and does not change or assume anything beyond the existing project files.

## 1. Dataset Information

### Dataset paths

The notebook loads:

- Training data: [modules/module_02/notebooks/02_feature_engineering.ipynb](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/modules/module_02/notebooks/02_feature_engineering.ipynb)
- [data/raw/train.csv](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/data/raw/train.csv)
- [data/raw/test.csv](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/data/raw/test.csv)

The notebook code is:

```python
train = pd.read_csv(PROJECT_ROOT / "data/raw/train.csv")
test = pd.read_csv(PROJECT_ROOT / "data/raw/test.csv")
```

### Training observations and features

- Training observations: `1460`
- Test observations: `1459`
- Original training columns: `81`, including `Id` and `SalePrice`
- Original model features after removing `Id` and `SalePrice`: `79`
- Engineered model features: `92`
- Target variable: `SalePrice`

These values are printed and displayed in the notebook.

### Id handling

`Id` is excluded from the model features:

```python
X = train.drop(columns=[TARGET, "Id"])
```

It is an identifier, not a predictive feature. Module 3 should do the same.

### SalePrice transformation

Module 2 does **not** apply `np.log1p()` or `np.expm1()`. It uses the original `SalePrice` values in dollars:

```python
TARGET = "SalePrice"
X = train.drop(columns=[TARGET, "Id"])
y = train[TARGET]
```

Therefore, all Module 2 RMSE values are in the original dollar scale, not log SalePrice scale. Module 3 must create a separate log-transformed target with `np.log1p()` if it follows the Module 3 requirement. The Module 2 Ridge result cannot be directly compared with log-RMSE unless it is retrained and evaluated on the same log target.

## 2. Feature Engineering

### Original and engineered features

Module 2 starts with 79 features after removing `Id` and `SalePrice`. It adds 13 features, resulting in 92 columns.

The engineered-feature implementation is the `create_features(df)` function in [modules/module_02/notebooks/02_feature_engineering.ipynb](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/modules/module_02/notebooks/02_feature_engineering.ipynb).

### Engineered feature calculations

| Feature | Calculation |
|---|---|
| `TotalSF` | `TotalBsmtSF + 1stFlrSF + 2ndFlrSF`; missing basement area is filled with zero |
| `TotalBathrooms` | `FullBath + 0.5*HalfBath + BsmtFullBath + 0.5*BsmtHalfBath`; missing values are filled with zero |
| `HouseAge` | `(YrSold - YearBuilt).clip(lower=0)` |
| `RemodelAge` | `(YrSold - YearRemodAdd).clip(lower=0)` |
| `TotalPorchSF` | Sum of `OpenPorchSF`, `EnclosedPorch`, `3SsnPorch`, and `ScreenPorch`; missing values are filled with zero |
| `TotalOutdoorSF` | `TotalPorchSF + WoodDeckSF`, with deck missing values filled with zero |
| `QualityArea` | `OverallQual * GrLivArea` |
| `GarageQualityArea` | Garage quality score multiplied by `GarageArea`; no garage contributes zero area and/or quality |
| `BasementQualityArea` | Basement quality score multiplied by `TotalBsmtSF`; no basement contributes zero |
| `TotalRooms` | `TotRmsAbvGrd` |
| `HasGarage` | `1` if `GarageArea > 0`, otherwise `0` |
| `HasBasement` | `1` if `TotalBsmtSF > 0`, otherwise `0` |
| `AreaPerRoom` | `GrLivArea / TotRmsAbvGrd`; room count zero is replaced with `NaN` before division |

The quality score mapping is:

```python
quality_map = {
    "Ex": 5,
    "Gd": 4,
    "TA": 3,
    "Fa": 2,
    "Po": 1
}
```

The garage and basement quality features use this mapping. Missing or unknown quality values are mapped to zero.

### Relevant feature-engineering code

```python
def create_features(df):
    df = df.copy()

    df["TotalSF"] = (
        df["TotalBsmtSF"].fillna(0)
        + df["1stFlrSF"].fillna(0)
        + df["2ndFlrSF"].fillna(0)
    )
    df["TotalBathrooms"] = (
        df["FullBath"].fillna(0)
        + 0.5 * df["HalfBath"].fillna(0)
        + df["BsmtFullBath"].fillna(0)
        + 0.5 * df["BsmtHalfBath"].fillna(0)
    )
    df["HouseAge"] = (
        df["YrSold"] - df["YearBuilt"]
    ).clip(lower=0)
    df["RemodelAge"] = (
        df["YrSold"] - df["YearRemodAdd"]
    ).clip(lower=0)

    return df
```

The notebook performs all 13 engineered-feature operations in this function and applies the function with:

```python
X_engineered = create_features(X)
```

The engineered-feature list is also present as `new_features` in the notebook.

### Target encoding

Module 2 defines and uses `NeighborhoodOOFEncoder` when `use_target_encoding=True`.

This encoder:

- Calculates the global training mean.
- Uses a smoothed neighbourhood mean.
- Fits a 5-fold OOF mapping during `fit_transform`.
- Uses a full training-fold mapping during `transform`.
- Falls back to the training-fold mean or global mean for unseen neighbourhood values.

The smoothing formula is:

```python
(
    neighborhood_count * neighborhood_mean
    + smoothing * fold_or_global_mean
) / (neighborhood_count + smoothing)
```

### Leakage prevention in feature engineering

The basic engineered features are deterministic transformations of the same observation and do not use the target or future observations. However, the `NeighborhoodOOFEncoder` is the only target-dependent component and is designed to use OOF mappings.

Inside `NeighborhoodOOFEncoder.fit_transform`, the encoder creates 5 shuffled KFold splits and for each validation portion uses only the corresponding training portion:

```python
kfold = KFold(
    n_splits=self.n_splits,
    shuffle=True,
    random_state=self.random_state
)

for train_idx, valid_idx in kfold.split(X):
    fold_data = pd.DataFrame({
        "Neighborhood": X.iloc[train_idx, 0].values,
        "target": y[train_idx]
    })
```

For this encoder to be fully pipeline-safe, it must remain inside an outer cross-validation fit. Module 3 should avoid fitting any target encoder on the complete data before cross-validation.

## 3. Preprocessing Pipeline

### Numerical imputation

Numerical columns use median imputation:

```python
("imputer", SimpleImputer(strategy="median"))
```

### Categorical imputation

Categorical columns use most-frequent imputation:

```python
("imputer", SimpleImputer(strategy="most_frequent"))
```

### Numerical scaling

Every numerical pipeline in Module 2 uses `StandardScaler`:

```python
("scaler", StandardScaler())
```

### Categorical encoding

Categorical columns use:

```python
("encoder", OneHotEncoder(handle_unknown="ignore"))
```

### ColumnTransformer

Module 2 identifies numeric and categorical columns by pandas data type and adds separate transformations:

```python
numeric_columns = data.select_dtypes(include=np.number).columns.tolist()
categorical_columns = data.select_dtypes(exclude=np.number).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder="drop"
)
```

When target encoding is enabled, `Neighborhood` is removed from ordinary categorical encoding and passed to `NeighborhoodOOFEncoder`.

### sklearn Pipeline

The final pipeline combines preprocessing and the estimator:

```python
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])
```

Function location: `build_pipeline(data, model, use_target_encoding=False)` in [modules/module_02/notebooks/02_feature_engineering.ipynb](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/modules/module_02/notebooks/02_feature_engineering.ipynb).

No reusable Python source implementation exists in `modules/module_02/src/`; that directory contains only `.gitkeep`.

## 4. Ridge Regression

### Implementation

Module 2 uses:

```python
Ridge()
```

The tuning grid is:

```python
"Ridge": (
    Ridge(),
    {
        "model__alpha": [0.1, 1, 10, 100]
    }
)
```

The alpha is tuned with `GridSearchCV`, not `RandomizedSearchCV`.

### Fold-wise tuned alpha values

The notebook output records the following Ridge alpha values:

| Fold | Best alpha |
|---:|---:|
| 1 | 100 |
| 2 | 100 |
| 3 | 1 |
| 4 | 100 |
| 5 | 100 |

The report also stores these exact values in `Best Parameters`.

This means Ridge is not defined by one final fixed alpha. It is tuned separately in each outer fold.

### Scoring metric

The tuning and cross-validation scoring is:

```python
scoring="neg_root_mean_squared_error"
```

The notebook separately calculates the outer-fold RMSE with:

```python
rmse = np.sqrt(
    mean_squared_error(y_valid, fold_prediction)
)
```

### Target transformation

Module 2 does not transform `y`. Ridge is trained on the original `SalePrice` dollar values.

### Final preprocessing pipeline

The Ridge loop calls:

```python
pipeline = build_pipeline(
    X_engineered,
    estimator,
    use_target_encoding=True
)
```

This pipeline includes:

- Median-imputed scaled numeric features.
- One-hot encoded categorical features.
- OOF-smoothed `Neighborhood`.
- Ridge as the final estimator.

### Prediction generation

Inside each outer fold:

1. Fit `GridSearchCV` on outer training data.
2. Choose the best inner-fold alpha.
3. Predict outer validation data.
4. Store predictions in a fold-specific array.
5. Calculate outer validation RMSE.

## 5. Cross-Validation

### Outer cross-validation

```python
outer_cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
```

- Method: shuffled `KFold`
- Folds: `5`
- Repetitions: none
- Random state: `42`

### Inner cross-validation

```python
inner_cv = KFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)
```

- Method: shuffled `KFold`
- Folds: `3`
- Random state: `42`

This is nested cross-validation: hyperparameters are selected by inner CV inside each outer training fold.

### Ablation cross-validation

The ablation study uses the same 5-fold outer configuration:

```python
ablation_cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
```

It is reused for original features, engineered features, and removing one engineered feature at a time.

### RepeatedKFold

Module 2 does not use `RepeatedKFold`. It uses a single 5-fold outer CV.

### Same folds for model comparisons

The notebook constructs one `outer_cv` object and reuses it for Linear Regression, Ridge, Lasso, and ElasticNet. The KFold generator with `random_state=42` is deterministic. This provides identical fold assignments for these model comparisons.

For Module 3 paired Ridge comparison, Ridge must be retrained on the exact Module 3 outer folds and target, or the existing Ridge metrics must be clearly identified as not directly comparable.

### RMSE calculation

```python
rmse = np.sqrt(mean_squared_error(y_valid, fold_prediction))
```

The mean and standard deviation are calculated as:

```python
np.mean(fold_scores)
np.std(fold_scores)
```

## 6. Module 2 Results

### Ridge results

The [model_comparison.csv](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/modules/module_02/reports/model_comparison.csv) file contains:

- Ridge mean RMSE: `36098.333129860446`
- Ridge standard deviation: `17335.13568645701`
- Ridge MAE: `17667.69923125193`
- Ridge R²: `0.7457348439192304`

The notebook's Ridge fold-wise RMSE values are:

| Fold | Ridge RMSE |
|---:|---:|
| 1 | 30524.09 |
| 2 | 30861.75 |
| 3 | 70218.58 |
| 4 | 26466.62 |
| 5 | 22420.62 |

These values are available in notebook output. They are not included as separate columns in the CSV report.

### Complete model comparison

| Model | Mean RMSE | Std RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Linear Regression | 37674.881385983565 | 15379.723406844647 | 20107.11108832345 | 0.7374364849702246 |
| Ridge | 36098.333129860446 | 17335.13568645701 | 17667.69923125193 | 0.7457348439192304 |
| Lasso | 37795.615486076174 | 18725.379302271584 | 17607.29837533689 | 0.7178994735738832 |
| ElasticNet | 35323.14399494736 | 15595.215911329758 | 17572.059354679797 | 0.7635983447309098 |

The exact values in [model_comparison.csv](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/modules/module_02/reports/model_comparison.csv) should be treated as authoritative.

### Ablation results

| Experiment | RMSE | Std RMSE | Change vs Full RMSE |
|---|---:|---:|---:|
| Original features | 33430.89882820002 | 10722.0245893392 | -1692.155081959958 |
| Without BasementQualityArea | 34633.32635917179 | 13977.346810800089 | -489.72755098818743 |
| Without QualityArea | 34763.95286451081 | 13050.724978787357 | -359.1010456491713 |
| Without AreaPerRoom | 34943.96147185649 | 14635.761748068511 | -179.09243830348714 |
| Without HasBasement | 35073.46235626956 | 14866.694971777571 | -49.591553890415526 |
| Without TotalRooms | 35100.832908988195 | 14925.803621012654 | -22.221001171783428 |
| Without HouseAge | 35118.95116182546 | 14927.74912085879 | -4.102748334516946 |
| Without TotalSF | 35120.545750271755 | 14931.699973482802 | -2.508159888224327 |
| Without TotalBathrooms | 35122.58881958426 | 14937.699456988286 | -0.4650905757152941 |
| Without RemodelAge | 35122.60632991667 | 14934.388525989101 | -0.4475802433080389 |
| Without TotalPorchSF | 35122.79077187478 | 14933.836462129455 | -0.26313828519778326 |
| All engineered features | 35123.05391015998 | 14934.00653473478 | 0.0 |
| Without TotalOutdoorSF | 35123.381438335295 | 14934.666795508096 | 0.3275281753158197 |
| Without GarageQualityArea | 35150.30085994312 | 14947.185341586075 | 27.246949783140735 |
| Without HasGarage | 35153.972298754335 | 14966.753377584148 | 30.918388594356657 |

Use [ablation_results.csv](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/modules/module_02/reports/ablation_results.csv) for exact full precision.

### Best-performing feature configuration

In the ablation study, the original feature set had the lowest Ridge ablation RMSE:

- Original features: `33430.89882820002`
- Full engineered features: `35123.05391015998`

Thus, **within the separate ablation experiment, the original feature set performed better than the full engineered set**. This does not change the model-comparison result, where ElasticNet was the best model among the four trained model types.

The two results answer different questions:

- Ablation: whether engineered features improve the fixed-alpha Ridge ablation model.
- Model comparison: which of four model types performs best under its own tuning.

### Missing fold-wise data

The module report provides Ridge and model fold values in notebook output, but it does not provide every model's exact fold-wise values in a standalone CSV. Module 3 cannot infer missing values.

## 7. Dependencies

### requirements.txt

[requirements.txt](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/requirements.txt) lists names but no pinned versions:

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- scipy
- jupyter
- ipykernel
- pytest
- joblib
- streamlit
- shap

XGBoost is not listed in `requirements.txt`.

### Installed versions observed in the current environment

| Library | Version | requirements.txt | Current installation |
|---|---:|---|---|
| pandas | 2.3.1 | Listed | Installed |
| numpy | 2.2.6 | Listed | Installed |
| scikit-learn | 1.7.1 | Listed | Installed |
| xgboost | 3.5.0 | Not listed | Installed |
| matplotlib | 3.10.5 | Listed | Installed |
| seaborn | 0.13.2 | Listed | Installed |
| scipy | 1.16.1 | Listed | Installed |
| joblib | 1.5.1 | Listed | Installed |

These installed versions were observed on the current machine. They should be recorded in a pinned requirements file for reproducibility before final delivery.

## 8. Module 3 Integration Recommendations

### Functions and logic to reuse

Because Module 2 has no `.py` source files, Module 3 should copy or extract these notebook components into its own source module:

1. `create_features(df)`
2. Numeric and categorical column identification.
3. Median numerical imputation.
4. Most-frequent categorical imputation.
5. `StandardScaler` for KNN and possibly Ridge.
6. `OneHotEncoder(handle_unknown="ignore")`.
7. `ColumnTransformer`.
8. `Pipeline`.
9. `NeighborhoodOOFEncoder`, if Neighborhood target encoding is retained.
10. 5-fold shuffled `KFold` pattern.
11. `neg_root_mean_squared_error` scoring.
12. Outer-fold prediction and RMSE calculation pattern.

The existing [module_02_integration_summary.md](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/modules/module_03/reports/module_02_integration_summary.md) and future Module 3 source module should not import code directly from the notebook because notebook definitions are not package modules.

### New Module 3 components

Module 3 needs new implementations for:

- KNN regression and tuning.
- Random Forest regression and tuning.
- XGBoost regression and tuning.
- `RepeatedKFold` or the requested consistent outer CV.
- Learning curves.
- Bias-variance interpretation.
- Simple averaging OOF predictions.
- Ridge meta-model stacking.
- Genuine OOF base predictions.
- Paired fold-wise model comparison.
- Module 3 CSV and Markdown reports.
- Unit tests for feature engineering, preprocessing, RMSE, and ensemble functions.

### Comparing Module 3 models with Ridge

For a valid comparison:

1. Define one log target: `y = np.log1p(SalePrice)`.
2. Engineer features once from original training data outside CV.
3. Apply deterministic engineered features consistently.
4. Generate the same outer folds for Ridge and all Module 3 models.
5. Tune preprocessing and hyperparameters only on each outer training fold.
6. Calculate RMSE in log SalePrice units.
7. Recreate tuned Ridge using the same target and folds.
8. Compare Ridge and each model at the fold level.

Do not directly compare Module 2's dollar-scale Ridge RMSE with Module 3 log-RMSE. The metrics use different targets.

### Potential leakage risks

- Do not calculate engineered features that use target values outside CV.
- Do not fit imputers, scalers, encoders, or Ridge/OOF encoding on the complete dataset before split.
- Keep all preprocessing inside a pipeline.
- Fit target encoding from outer or inner training folds only.
- Generate stacking features only from predictions made on observations excluded from base-model training.
- Do not use base-model predictions on the same rows to fit the meta-model.
- Do not tune or select the Ridge meta-model using the same rows used for its stacking training labels.
- Do not use future validation data to tune hyperparameters.
- Do not compare with Module 2 Ridge by reusing Module 2 dollar-scale RMSE unless explicitly documenting the target mismatch.

## 9. Important Code References

### Dataset loading

**File:** [modules/module_02/notebooks/02_feature_engineering.ipynb](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/modules/module_02/notebooks/02_feature_engineering.ipynb)

**Code:**

```python
train = pd.read_csv(PROJECT_ROOT / "data/raw/train.csv")
test = pd.read_csv(PROJECT_ROOT / "data/raw/test.csv")
X = train.drop(columns=[TARGET, "Id"])
y = train[TARGET]
```

**Explanation:** Loads training and test CSV files, removes `Id` and `SalePrice` from features, and uses untransformed SalePrice as target.

### Feature engineering

**File:** [modules/module_02/notebooks/02_feature_engineering.ipynb](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/modules/module_02/notebooks/02_feature_engineering.ipynb)

**Function:** `create_features(df)`

**Code:**

```python
X_engineered = create_features(X)
```

**Explanation:** Produces 13 deterministic engineered features and increases the feature count from 79 to 92.

### Target encoding

**File:** [modules/module_02/notebooks/02_feature_engineering.ipynb](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/modules/module_02/notebooks/02_feature_engineering.ipynb)

**Class:** `NeighborhoodOOFEncoder`

**Code:**

```python
kfold = KFold(
    n_splits=self.n_splits,
    shuffle=True,
    random_state=self.random_state
)
```

**Explanation:** Calculates OOF neighbourhood mappings using training-only groups and targets.

### Preprocessing and pipeline

**File:** [modules/module_02/notebooks/02_feature_engineering.ipynb](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/modules/module_02/notebooks/02_feature_engineering.ipynb)

**Function:** `build_pipeline(data, model, use_target_encoding=False)`

**Code:**

```python
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])
```

**Explanation:** Keeps imputation, scaling, encoding, target encoding, and model fitting in one sklearn pipeline.

### Ridge tuning

**File:** [modules/module_02/notebooks/02_feature_engineering.ipynb](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/modules/module_02/notebooks/02_feature_engineering.ipynb)

**Code:**

```python
search = GridSearchCV(
    estimator=pipeline,
    param_grid={"model__alpha": [0.1, 1, 10, 100]},
    scoring="neg_root_mean_squared_error",
    cv=inner_cv,
    n_jobs=-1
)
```

**Explanation:** Tunes Ridge alpha on each outer training fold using 3-fold inner CV.

### Outer and inner CV

**File:** [modules/module_02/notebooks/02_feature_engineering.ipynb](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/modules/module_02/notebooks/02_feature_engineering.ipynb)

**Code:**

```python
outer_cv = KFold(n_splits=5, shuffle=True, random_state=42)
inner_cv = KFold(n_splits=3, shuffle=True, random_state=42)
```

**Explanation:** Provides 5 outer folds and 3 inner tuning folds with deterministic random states.

### Ridge and model comparison

**Files:**

- [modules/module_02/reports/model_comparison.csv](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/modules/module_02/reports/model_comparison.csv)
- [modules/module_02/reports/module_02_summary.md](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/modules/module_02/reports/module_02_summary.md)

**Recorded Ridge result:** Mean RMSE `36098.333129860446`; standard deviation `17335.13568645701`.

**Explanation:** These are original-dollar-scale results and are not directly comparable with a Module 3 log-target evaluation.

### Ablation

**File:** [modules/module_02/reports/ablation_results.csv](/E:/OneDrive/Desktop/Vulance/Property-Valuation-Engine/modules/module_02/reports/ablation_results.csv)

**Fixed-alpha implementation:** `Ridge(alpha=ABLATION_ALPHA)` with `ABLATION_ALPHA = 10`.

**Key result:** Original features produced RMSE `33430.89882820002`; full engineered features produced RMSE `35123.05391015998`.

**Explanation:** In the fixed-alpha ablation experiment, the original feature set had lower RMSE than the engineered feature set.
