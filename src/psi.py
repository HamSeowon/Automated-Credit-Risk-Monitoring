import numpy as np
import pandas as pd

def make_edges(base, bins=10):
    edges = np.unique(np.nanpercentile(base, np.linspace(0, 100, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges

def bin_pct(values, edges, include_missing=True):
    values = np.asarray(values, dtype=float)
    counts = np.histogram(values[~np.isnan(values)], edges)[0]
    if include_missing:
        counts = np.append(counts, np.isnan(values).sum())
    return counts / counts.sum()

def make_categories(base):
    return sorted(pd.Series(base).fillna("missing").astype(str).unique().tolist())

def cat_pct(values, categories):
    s = pd.Series(values).fillna("missing").astype(str)
    s = s.where(s.isin(categories), "other")
    return s.value_counts(normalize=True).reindex(categories + ["other"], fill_value=0).values

def psi(exp_pct, act_pct):
    e = np.clip(exp_pct, 1e-6, None)
    a = np.clip(act_pct, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))