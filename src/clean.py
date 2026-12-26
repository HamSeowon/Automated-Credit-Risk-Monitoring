import numpy as np
import pandas as pd

CLEAN_NUM = ["credit_score", "orig_dti", "orig_ltv", "orig_rate", "orig_upb", "num_borrowers"]
NUM_COLS = ["credit_score", "orig_dti", "orig_ltv", "rate_spread", "orig_upb", "num_borrowers"]
CAT_COLS = ["loan_purpose", "occupancy", "first_time_homebuyer", "channel", "property_type"]
SENTINELS = {"credit_score": 9999, "orig_dti": 999, "orig_ltv": 999, "num_borrowers": 99}

def clean(df):
    df = df.copy()
    for c in CLEAN_NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c, bad in SENTINELS.items():
        df.loc[df[c] == bad, c] = np.nan
    for c in CAT_COLS:
        df[c] = df[c].str.strip().replace({"9": np.nan, "99": np.nan})
    df["market_rate"] = df.groupby("first_payment_date")["orig_rate"].transform("median")
    df["rate_spread"] = df["orig_rate"] - df["market_rate"]
    return df

if __name__ == "__main__":
    orig = clean(pd.read_parquet("data/processed/orig_2005_2020.parquet"))
    labels = pd.read_parquet("data/processed/labels.parquet")

    train = orig[orig["first_payment_date"] <= "201712"]
    train = train.merge(labels, left_on="loan_seq_num", right_index=True, how="inner")
    print(train.groupby("vintage")["default"].mean().round(4))
    print("Mean rate spread by vintage:\n", train.groupby("vintage")["rate_spread"].mean().round(3))

    train.to_parquet("data/processed/train.parquet")
    print("Saved:", train.shape)
