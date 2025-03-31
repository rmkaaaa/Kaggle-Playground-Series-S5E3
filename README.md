# Rainfall probabilities

[Kaggle](https://www.kaggle.com/competitions/playground-series-s5e3)

## Method

Five stratified folds compare prevalence, cloud cover, logistic regression, histogram boosting and a blend. Each fold learns its own imputation and scaling. Circular wind components and calendar phase avoid discontinuities. Random folds estimate performance on similar days and do not simulate a future season.

## Results

Mean ROC AUC rose from 0.8742 for cloud alone to 0.8944 for logistic regression. The blend had a slightly lower Brier score (0.1004 versus 0.1016). Fold variability exceeds the AUC gap. See [fold scores](folds.csv).

[Full comparison](scores.csv)

Для итогового прогноза выбрана логистическая регрессия по среднему ROC AUC. Разница со смесью мала.

## Reproduce

Place train.csv, test.csv and sample_submission.csv under `data/`. From the repository root, use Python 3.12 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
shasum -a 256 -c inputs.sha256
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python train.py
python -m unittest
```

The local submission.csv stays outside Git. No leaderboard submission is included.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
