# Module 3: Non-Linear Models, Tuning and Ensembles

## Evaluation setup

The Ames Housing training data contains 1,460 observations. `Id` is excluded from model features, and `SalePrice` is evaluated as `log1p(SalePrice)`. Preprocessing is kept inside sklearn pipelines. Models are compared using the same five shuffled outer folds (`KFold`, `random_state=42`) and RMSE on the log-price scale.

## Results

| Model | Mean RMSE | Std RMSE |
|---|---:|---:|
| KNN | 0.159206 | 0.017180 |
| Random Forest | 0.139373 | 0.021558 |
| XGBoost | 0.125601 | 0.018928 |
| Ridge | 0.142733 | 0.043368 |
| Simple Averaging | 0.131613 | 0.018683 |
| Stacking | 0.125854 | 0.021292 |

XGBoost has the lowest mean RMSE. Stacking improves on Ridge in four of five paired folds and improves on simple averaging in four of five folds, but its mean RMSE is slightly higher than XGBoost's.

## Learning-curve interpretation

The learning curves use fixed Stage 2 configurations and are diagnostic rather than an unbiased final performance estimate. Validation RMSE declines as training size increases for all three models. XGBoost has the lowest validation RMSE at every tested size. All models retain a training/validation gap; KNN has zero training RMSE at each size because training rows are their own zero-distance neighbors, so its training curve is not a useful generalization estimate.

## Stacking and paired evaluation

Stacking creates inner-fold out-of-fold predictions within each outer training fold, fits a Ridge meta-model (`alpha=1.0`) on those OOF features, and evaluates on the untouched outer validation fold. Base-model tuning is nested inside the inner training partitions. The saved stacking OOF file covers all 1,460 observations and all five outer folds.

## Result files

- `model_comparison.csv`: six-model mean and standard deviation RMSE table.
- `module_03_fold_results.csv`: Stage 2 model/fold scores and saved best parameters.
- `module_03_oof_predictions.csv`: Stage 2 OOF predictions.
- `module_03_paired_ridge_comparison.csv`: Stage 2 paired comparison against Ridge.
- `ensemble_comparison.csv` and `fold_wise_comparison.csv`: simple-average comparison and fold scores.
- `stacking_comparison.csv`, `stacking_fold_results.csv`, and `stacking_oof_predictions.csv`: stacking comparisons, fold scores, and predictions.
- `learning_curve_results.csv` and `learning_curves/`: learning-curve values and plots.

## Reproducibility and limitations

The workspace `.venv` used for this audit has Python 3.13.5, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, XGBoost 3.5.0, SciPy 1.18.1, and matplotlib 3.11.2. The project requirements file does not pin versions and does not list XGBoost.

Training times were not recorded. The saved KNN parameters do not include `leaf_size`, and the saved XGBoost parameters do not include `min_child_weight` or `reg_alpha`; those estimator defaults were used. No tuning was rerun to fill these gaps.
