# Rainfall probabilities

[Kaggle](https://www.kaggle.com/competitions/playground-series-s5e3)

## Method

Five stratified folds compare prevalence, cloud cover, logistic regression, histogram boosting and a blend. Each fold learns its own imputation and scaling. Circular wind components and calendar phase avoid discontinuities. Random folds estimate performance on similar days and do not simulate a future season.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
