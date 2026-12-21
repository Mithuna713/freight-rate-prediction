"""Freight rate prediction: cleaning, time-based validation, LightGBM, predictions."""
from __future__ import annotations
import numpy as np
import pandas as pd
import lightgbm as lgb

DATA = "data/"
SEED = 42

# ---------- cleaning / features ----------
def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def clean_features(df: pd.DataFrame, stats: dict | None = None) -> pd.DataFrame:
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["weight"] = d["weight"].abs()                      # negative weights = sign errors
    d["weight_missing"] = d["weight"].isna().astype(int)
    d["market_missing"] = d["market_index"].isna().astype(int)
    d["hav"] = haversine(d.pickup_lat, d.pickup_lon, d.delivery_lat, d.delivery_lon)
    d["detour"] = d["distance"] / d["hav"]
    d["distance_bad"] = (d["detour"] > 1.5).astype(int)  # impossible road/air ratio
    d["distance_fixed"] = np.where(d["distance_bad"] == 1, d["hav"] * 1.19, d["distance"])
    d["log_dist"] = np.log(d["distance_fixed"])
    d["dow"] = d["date"].dt.dayofweek
    d["dom"] = d["date"].dt.day
    d["equipment"] = d["equipment"].astype("category")
    for c in ["pickup", "delivery"]:
        d[c] = d[c].astype("category")
    d["lane"] = (d["pickup"].astype(str) + ">" + d["delivery"].astype(str))
    return d

# market_index is deliberately excluded: it drifts between periods and hurt out-of-time accuracy
FEATURES = ["distance_fixed", "log_dist", "weight", "weight_missing",
            "quote_signal", "equipment", "pickup", "delivery", "pickup_lat", "pickup_lon",
            "delivery_lat", "delivery_lon", "hav", "dow", "dom", "distance_bad"]

def label_filter(d: pd.DataFrame) -> pd.Series:
    """Drop clearly corrupted labels (rate/mile spikes) from TRAINING only."""
    rpm = d["posted_rate"] / d["distance_fixed"]
    med = rpm.groupby(d["equipment"], observed=True).transform("median")
    return (rpm > 0.5 * med) & (rpm < 2.0 * med)

PARAMS = dict(objective="regression_l1", learning_rate=0.03, num_leaves=31, min_child_samples=40,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              n_estimators=1500, random_state=SEED, verbose=-1, n_jobs=1)

def fit(train: pd.DataFrame, n_estimators=None, features=FEATURES):
    p = dict(PARAMS)
    if n_estimators: p["n_estimators"] = n_estimators
    m = lgb.LGBMRegressor(**p)
    # target: log(rate per mile) -> removes distance scale, multiplicative errors
    y = np.log(train["posted_rate"] / train["distance_fixed"])
    m.fit(train[features], y)
    return m

def predict(m, d, features=FEATURES):
    return np.exp(m.predict(d[features])) * d["distance_fixed"].values

def metrics(y, p):
    return dict(MAE=float(np.mean(np.abs(y - p))), RMSE=float(np.sqrt(np.mean((y - p) ** 2))),
                MAPE=float(np.mean(np.abs(y - p) / y) * 100), MedAPE=float(np.median(np.abs(y - p) / y) * 100))

def december_inputs(train_raw, val_raw):
    """Build December chart rows; quote_signal = daily mean from validation.csv (known market feature)."""
    dec = pd.read_csv(DATA + "december_chart_inputs.csv")
    loc = pd.concat([train_raw[["pickup", "pickup_lat", "pickup_lon"]].rename(columns=lambda c: c.replace("pickup_", "").replace("pickup", "city")),
                     train_raw[["delivery", "delivery_lat", "delivery_lon"]].rename(columns=lambda c: c.replace("delivery_", "").replace("delivery", "city"))]).drop_duplicates("city").set_index("city")
    for side in ["pickup", "delivery"]:
        dec[side + "_lat"] = dec[side].map(loc["lat"]); dec[side + "_lon"] = dec[side].map(loc["lon"])
    sig = val_raw.groupby("date")["quote_signal"].mean()
    dec["quote_signal"] = dec["date"].map(sig)
    dec["market_index"] = np.nan  # unused by the model
    return dec


def main():
    tr_raw = pd.read_csv(DATA + "train_test.csv"); va_raw = pd.read_csv(DATA + "validation.csv")
    tr = clean_features(tr_raw).sort_values("date").reset_index(drop=True); va = clean_features(va_raw)

    # time-based holdout: train Jan-Aug, hold out Sep-Oct (mimics forecasting future months)
    cut = pd.Timestamp("2025-09-01"); a, b = tr[tr.date < cut], tr[tr.date >= cut]
    ka, kb = label_filter(a), label_filter(b)
    base = (a[ka].assign(rpm=lambda x: x.posted_rate / x.distance_fixed).groupby("equipment", observed=True).rpm.median())
    pb = b["equipment"].map(base).astype(float) * b["distance_fixed"]
    pm = predict(fit(a[ka]), b)
    print("Holdout Sep-Oct | baseline      ", {k: round(v, 2) for k, v in metrics(b.posted_rate, pb).items()})
    print("Holdout Sep-Oct | LightGBM      ", {k: round(v, 2) for k, v in metrics(b.posted_rate, pm).items()})
    print("Holdout Sep-Oct | LightGBM clean", {k: round(v, 2) for k, v in metrics(b.posted_rate[kb], pm[kb.values]).items()})

    # final model on all labeled data
    model = fit(tr[label_filter(tr)])
    sub = pd.DataFrame({"load_id": va_raw["load_id"], "predicted_rate": predict(model, va).round(2)})
    tmpl = pd.read_csv(DATA + "validation_predictions_template.csv")
    assert list(tmpl.load_id) == list(sub.load_id) and sub.predicted_rate.gt(0).all()
    sub.to_csv("validation_predictions.csv", index=False)

    dec = december_inputs(tr_raw, va_raw)
    dd = clean_features(dec.assign(date=dec["date"]))
    out = pd.read_csv(DATA + "december_chart_inputs.csv")
    out["predicted_rate"] = predict(model, dd).round(2)
    out.to_csv(DATA + "december_chart_inputs_completed.csv", index=False)
    print(out.predicted_rate.describe().round(1).to_dict())


if __name__ == "__main__":
    main()
