import pandas as pd
from psi import make_edges, bin_pct, make_categories, cat_pct, psi

base = pd.read_parquet("data/processed/baseline.parquet")

edges = make_edges(base["credit_score"])
exp = bin_pct(base["credit_score"], edges)
half = base.sample(frac=0.5, random_state=1)

results = {
    "1. same data (half sample)": psi(exp, bin_pct(half["credit_score"], edges)),
    "2. credit score -10": psi(exp, bin_pct(base["credit_score"] - 10, edges)),
    "3. credit score -40": psi(exp, bin_pct(base["credit_score"] - 40, edges)),
}

cats = make_categories(base["loan_purpose"])
exp_c = cat_pct(base["loan_purpose"], cats)
refi = pd.concat([base["loan_purpose"], pd.Series(["N"] * len(base))])
results["4. refinance surge"] = psi(exp_c, cat_pct(refi, cats))

print("Edges for num_borrowers:", len(make_edges(base["num_borrowers"])))
for name, value in results.items():
    print(f"{name:30s} PSI = {value:.4f}")