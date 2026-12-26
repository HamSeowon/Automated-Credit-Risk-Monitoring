import json
from pathlib import Path
import numpy as np
import pandas as pd
from psi import psi

PSI_ALERT = 0.25
JUMP_RATIO = 2.0
JUMP_MIN = 0.005

def add_jump_flags(dlq):
    dlq = dlq.sort_index().copy()
    for c in ["dlq60_rate", "forb_rate"]:
        trailing = dlq[c].shift(1).rolling(12, min_periods=3).mean()
        dlq[f"{c}_jump"] = (dlq[c] >= JUMP_RATIO * trailing) & (dlq[c] - trailing >= JUMP_MIN)
    return dlq

def monitor_month(m, data, dlq, macro=None):
    base, cur = data["baseline"], data["months"][m]
    row = {"month": m, "n_loans": cur["n_loans"], "mean_pd": cur["mean_pd"], "mean_rate": cur["mean_rate"]}
    for group in ["bins", "cats"]:
        for c in base[group]:
            row[f"psi_{c}"] = psi(np.array(base[group][c]), np.array(cur[group][c]))
    for c in base["missing"]:
        row[f"miss_{c}"] = cur["missing"][c]

    d = dlq.loc[int(m)]
    row["dlq60_rate"], row["forb_rate"] = float(d["dlq60_rate"]), float(d["forb_rate"])

    row["score_alert"] = row["psi_pd"] >= PSI_ALERT
    row["credit_alert"] = bool(d["dlq60_rate_jump"] or d["forb_rate_jump"])
    row["macro_alert"] = False
    if macro is not None:
        prev = int((pd.Period(m, freq="M") - 1).strftime("%Y%m"))
        row["unrate"] = float(macro.loc[prev, "unrate"])
        row["macro_alert"] = bool(macro.loc[prev, "sahm_signal"])

    feature_psi = {k: v for k, v in row.items() if k.startswith("psi_") and k != "psi_pd"}
    row["watch_features"] = ",".join(k[4:] for k, v in feature_psi.items() if v >= PSI_ALERT)
    row["alert"] = row["score_alert"] or row["credit_alert"] or row["macro_alert"]
    return row

if __name__ == "__main__":
    data = json.load(open("results/monthly_bins.json"))
    dlq = add_jump_flags(pd.read_csv("results/portfolio_dlq.csv", index_col=0))
    macro = pd.read_csv("results/macro.csv", index_col=0) if Path("results/macro.csv").exists() else None
    rows = [monitor_month(m, data, dlq, macro) for m in data["months"]]
    out = pd.DataFrame(rows)
    out.to_csv("results/monthly_metrics.csv", index=False)
    cols = ["month", "mean_pd", "psi_pd", "dlq60_rate", "forb_rate", "unrate",
            "score_alert", "credit_alert", "macro_alert", "watch_features"]
    print(out[[c for c in cols if c in out]].round(4).to_string(index=False))
