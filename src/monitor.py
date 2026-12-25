import json
import numpy as np
import pandas as pd
from psi import psi

PSI_ALERT = 0.25

def monitor_month(m, data, dlq):
    base, cur = data["baseline"], data["months"][m]
    row = {"month": m, "n_loans": cur["n_loans"], "mean_pd": cur["mean_pd"], "mean_rate": cur["mean_rate"]}
    for group in ["bins", "cats"]:
        for c in base[group]:
            row[f"psi_{c}"] = psi(np.array(base[group][c]), np.array(cur[group][c]))
    for c in base["missing"]:
        row[f"miss_{c}"] = cur["missing"][c]
    row["dlq60_rate"] = float(dlq.loc[int(m), "dlq60_rate"])
    row["forb_rate"] = float(dlq.loc[int(m), "forb_rate"])
    feature_psi = {k: v for k, v in row.items() if k.startswith("psi_")}
    row["max_psi_feature"] = max(feature_psi, key=feature_psi.get)
    row["alert"] = max(feature_psi.values()) >= PSI_ALERT
    return row

if __name__ == "__main__":
    data = json.load(open("results/monthly_bins.json"))
    dlq = pd.read_csv("results/portfolio_dlq.csv", index_col=0)
    rows = [monitor_month(m, data, dlq) for m in data["months"]]
    out = pd.DataFrame(rows)
    out.to_csv("results/monthly_metrics.csv", index=False)
    cols = ["month", "mean_pd", "psi_pd", "psi_orig_rate", "psi_loan_purpose",
            "dlq60_rate", "forb_rate", "max_psi_feature", "alert"]
    print(out[cols].round(4).to_string(index=False))