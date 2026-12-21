# Module 2: Feature Engineering & Linear Models

## 1. Feature Engineering

Created 13 engineered feature candidates.

| Feature             | Description                                  |
|:--------------------|:---------------------------------------------|
| TotalSF             | Total basement and floor area                |
| TotalBathrooms      | Combined full and half bathrooms             |
| HouseAge            | Age of property at sale                      |
| RemodelAge          | Years since last remodeling                  |
| TotalPorchSF        | Combined porch area                          |
| TotalOutdoorSF      | Combined outdoor living area                 |
| QualityArea         | Overall quality multiplied by living area    |
| GarageQualityArea   | Garage quality multiplied by garage area     |
| BasementQualityArea | Basement quality multiplied by basement area |
| TotalRooms          | Number of rooms above ground                 |
| HasGarage           | Garage availability indicator                |
| HasBasement         | Basement availability indicator              |
| AreaPerRoom         | Living area divided by room count            |

## 2. Model Comparison

| Model             |   Mean RMSE |   Std RMSE |     MAE |       R2 | Best Parameters                                                                                                                                                                                                                            |
|:------------------|------------:|-----------:|--------:|---------:|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Linear Regression |     37674.9 |    15379.7 | 20107.1 | 0.737436 | [{}, {}, {}, {}, {}]                                                                                                                                                                                                                       |
| Ridge             |     36098.3 |    17335.1 | 17667.7 | 0.745735 | [{'model__alpha': 100}, {'model__alpha': 100}, {'model__alpha': 1}, {'model__alpha': 100}, {'model__alpha': 100}]                                                                                                                          |
| Lasso             |     37795.6 |    18725.4 | 17607.3 | 0.717899 | [{'model__alpha': 1}, {'model__alpha': 1}, {'model__alpha': 1}, {'model__alpha': 1}, {'model__alpha': 1}]                                                                                                                                  |
| ElasticNet        |     35323.1 |    15595.2 | 17572.1 | 0.763598 | [{'model__alpha': 0.1, 'model__l1_ratio': 0.2}, {'model__alpha': 0.1, 'model__l1_ratio': 0.5}, {'model__alpha': 0.01, 'model__l1_ratio': 0.5}, {'model__alpha': 1, 'model__l1_ratio': 0.8}, {'model__alpha': 0.1, 'model__l1_ratio': 0.2}] |

## 3. Residual Diagnostics

Best model: ElasticNet

Breusch-Pagan LM p-value: 0.000000


## 4. Feature Ablation

| Experiment                  |    RMSE |   Std RMSE |   Change vs Full RMSE |
|:----------------------------|--------:|-----------:|----------------------:|
| Original features           | 33430.9 |    10722   |          -1692.16     |
| Without BasementQualityArea | 34633.3 |    13977.3 |           -489.728    |
| Without QualityArea         | 34764   |    13050.7 |           -359.101    |
| Without AreaPerRoom         | 34944   |    14635.8 |           -179.092    |
| Without HasBasement         | 35073.5 |    14866.7 |            -49.5916   |
| Without TotalRooms          | 35100.8 |    14925.8 |            -22.221    |
| Without HouseAge            | 35119   |    14927.7 |             -4.10275  |
| Without TotalSF             | 35120.5 |    14931.7 |             -2.50816  |
| Without TotalBathrooms      | 35122.6 |    14937.7 |             -0.465091 |
| Without RemodelAge          | 35122.6 |    14934.4 |             -0.44758  |
| Without TotalPorchSF        | 35122.8 |    14933.8 |             -0.263138 |
| All engineered features     | 35123.1 |    14934   |              0        |
| Without TotalOutdoorSF      | 35123.4 |    14934.7 |              0.327528 |
| Without GarageQualityArea   | 35150.3 |    14947.2 |             27.2469   |
| Without HasGarage           | 35154   |    14966.8 |             30.9184   |

## 5. Conclusion

Models were evaluated using nested cross-validation. Residual diagnostics were performed using out-of-fold predictions. Feature ablation was used to assess the contribution of engineered features.
