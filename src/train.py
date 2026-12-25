import json
from pathlib import Path
import joblib
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from clean import NUM_COLS, CAT_COLS

X_COLS = NUM_COLS + CAT_COLS

def build_model():
    num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    prep = ColumnTransformer([("num", num, NUM_COLS), ("cat", cat, CAT_COLS)])
    return Pipeline([("prep", prep), ("lr", LogisticRegression(max_iter=1000))])

if __name__ == "__main__":
    df = pd.read_parquet("data/processed/train.parquet")

    # verify through splitting by periods
    dev = df[df["first_payment_date"] <= "201512"]
    oot = df[df["first_payment_date"] > "201512"]
    model = build_model().fit(dev[X_COLS], dev["default"])
    p = model.predict_proba(oot[X_COLS])[:, 1]
    y = oot["default"].values
    auc = roc_auc_score(y, p)
    ks = ks_2samp(p[y == 1], p[y == 0]).statistic
    print(f"OOT AUC {auc:.3f} | Gini {2 * auc - 1:.3f} | KS {ks:.3f}")

    # check
    check = pd.DataFrame({"pred_pd": p, "actual": y})
    check["bucket"] = pd.qcut(check["pred_pd"], 10, labels=False, duplicates="drop")
    print(check.groupby("bucket")[["pred_pd", "actual"]].mean().round(4))
    print(f"Mean predicted PD {p.mean():.4f} | Actual default rate {y.mean():.4f}")

    # check  coefficients
    names = model.named_steps["prep"].get_feature_names_out()
    coefs = model.named_steps["lr"].coef_[0]
    print(pd.Series(coefs, index=names).sort_values().round(3))

    # save results
    Path("results").mkdir(exist_ok=True)
    metrics = {"oot_auc": round(auc, 3), "gini": round(2 * auc - 1, 3), "ks": round(ks, 3),
               "mean_pred_pd": round(float(p.mean()), 4), "actual_rate": round(float(y.mean()), 4),
               "n_dev": len(dev), "n_oot": len(oot)}
    Path("results/model_metrics.json").write_text(json.dumps(metrics, indent=2))

    # save datas
    Path("models").mkdir(exist_ok=True)
    final = build_model().fit(df[X_COLS], df["default"])
    joblib.dump(final, "models/pd_model.pkl")

    base = df[df["first_payment_date"] >= "201501"].copy()
    base["pd"] = final.predict_proba(base[X_COLS])[:, 1]
    base[X_COLS + ["pd"]].to_parquet("data/processed/baseline.parquet")
    print("Saved model and baseline:", base.shape)