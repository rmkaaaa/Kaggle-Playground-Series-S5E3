import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, brier_score_loss

DATA = Path("data")
SEED = 42




def read(name):
    return pd.read_csv(DATA / f"{name}.csv")


def unique(ids):
    if ids.empty or ids.isna().any() or not ids.is_unique:
        raise ValueError("Expected unique nonempty keys")


def finite(values):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite result")




def features(df):
    x = df.drop(columns=["id", "rainfall"], errors="ignore").copy()
    phase = x.pop("day") * 2 * np.pi / 365
    x["season_sin"] = np.sin(phase)
    x["season_cos"] = np.cos(phase)
    angle = np.deg2rad(x.pop("winddirection"))
    x["wind_x"] = x.windspeed * np.cos(angle)
    x["wind_y"] = x.windspeed * np.sin(angle)
    x["range"] = x.maxtemp - x.mintemp
    x["depression"] = x.temparature - x.dewpoint
    return x


def linear():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=.3, max_iter=500))


def trees():
    return HistGradientBoostingClassifier(max_leaf_nodes=7, max_iter=90,
                                          learning_rate=.05, l2_regularization=5,
                                          random_state=SEED)


def candidates(train, future):
    y = train.rainfall
    yield "prior", np.full(len(future), y.mean())
    x, z = features(train), features(future)
    yield "cloud", linear().fit(x[["cloud"]], y).predict_proba(z[["cloud"]])[:, 1]
    a = linear().fit(x, y).predict_proba(z)[:, 1]
    b = trees().fit(x, y).predict_proba(z)[:, 1]
    yield "linear", a
    yield "trees", b
    yield "blend", (a + b) / 2


def folds(df):
    return StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, df.rainfall)


def evaluate(df):
    rows = []
    for i, (a, b) in enumerate(folds(df)):
        valid = df.iloc[b]
        for name, p in candidates(df.iloc[a], valid):
            rows.append(dict(fold=i, model=name, auc=roc_auc_score(valid.rainfall, p),
                             brier=brier_score_loss(valid.rainfall, p)))
    return pd.DataFrame(rows)


def submit(test, p):
    sample = read("sample_submission")
    finite(p)
    if not sample.id.equals(test.id) or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Invalid rain submission")
    sample.assign(rainfall=p).to_csv("submission.csv", index=False)


def main():
    train, test = read("train"), read("test")
    unique(train.id)
    unique(test.id)
    scores = evaluate(train)
    scores.to_csv("folds.csv", index=False)
    summary = scores.groupby("model").agg(auc=("auc", "mean"), sd=("auc", "std"),
                                          brier=("brier", "mean"))
    summary.to_csv("scores.csv")
    print(summary)
    best = summary.auc.idxmax()
    submit(test, next(p for k, p in candidates(train, test) if k == best))


if __name__ == "__main__":
    main()
