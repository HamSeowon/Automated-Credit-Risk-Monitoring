import json
import joblib
import pandas as pd
from clean import clean, NUM_COLS, CAT_COLS
from psi import make_edges, bin_pct, make_categories, cat_pct

X_COLS = NUM_COLS + CAT_COLS
NUM_PSI = ["credit_score", "orig_dti", "orig_ltv", "rate_spread", "orig_upb", "pd"]
CAT_PSI = ["loan_purpose", "occupancy", "first_time_homebuyer", "channel", "property_type", "num_borrowers"]
MONTHS = pd.period_range("2019-01", "2020-12", freq="M").strftime("%Y%m")
ASSIST_COL = 29

model = joblib.load("models/pd_model.pkl")
base = pd.read_parquet("data/processed/baseline.parquet")
orig = clean(pd.read_parquet("data/processed/orig_2005_2020.parquet"))

edges = {c: make_edges(base[c]) for c in NUM_PSI}
cats = {c: make_categories(base[c]) for c in CAT_PSI}

def summarize(df):
    return {
        "bins": {c: bin_pct(df[c], edges[c], include_missing=False).tolist() for c in NUM_PSI},
        "cats": {c: cat_pct(df[c], cats[c]).tolist() for c in CAT_PSI},
        "missing": {c: float(df[c].isna().mean()) for c in NUM_PSI},
    }

out = {"baseline": summarize(base), "months": {}}
for m in MONTHS:
    cur = orig[orig["first_payment_date"] == m].copy()
    cur["pd"] = model.predict_proba(cur[X_COLS])[:, 1]
    out["months"][m] = {"n_loans": len(cur), "mean_pd": float(cur["pd"].mean()),
                        "mean_rate": float(cur["orig_rate"].mean()), **summarize(cur)}
    print(m, len(cur), round(cur["pd"].mean(), 4))

with open("results/monthly_bins.json", "w") as f:
    json.dump(out, f)

# A-2. 기존 대출(2015~2018 빈티지)의 월별 연체율과 상환 유예 비율
def portfolio_dlq(year):
    path = f"data/raw/sample_{year}/sample_perf_{year}.txt"
    reader = pd.read_csv(path, sep="|", header=None, dtype=str,
                         usecols=[1, 3, ASSIST_COL], chunksize=1_000_000)
    parts = []
    for ch in reader:
        ch.columns = ["period", "dlq_status", "assist"]
        ch = ch[ch["period"].between("201901", "202012")]
        dlq = pd.to_numeric(ch["dlq_status"], errors="coerce")
        dlq[ch["dlq_status"] == "RA"] = 99
        ch = ch.assign(dlq60=dlq >= 2, forb=ch["assist"] == "F")
        parts.append(ch.groupby("period").agg(dlq60=("dlq60", "sum"),
                                              forb=("forb", "sum"), n=("dlq60", "size")))
    return pd.concat(parts)

agg = pd.concat([portfolio_dlq(y) for y in range(2015, 2019)]).groupby(level=0).sum()
agg["dlq60_rate"] = agg["dlq60"] / agg["n"]
agg["forb_rate"] = agg["forb"] / agg["n"]
agg[["dlq60_rate", "forb_rate"]].to_csv("results/portfolio_dlq.csv")
print("Saved monthly_bins.json and portfolio_dlq.csv")