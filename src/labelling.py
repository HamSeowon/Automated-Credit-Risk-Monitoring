from pathlib import Path
import pandas as pd

'''
{year} loans : (number of loans in year)
default rate: ()
'''
def make_labels(year):
    path = f"data/raw/sample_{year}/sample_perf_{year}.txt"
    #0: loan seq number, 3:status, 4: loan age
    #read in chucks: 1_000_000 
    reader = pd.read_csv(path, sep="|", header=None, dtype=str,
                         usecols=[0, 3, 4], chunksize=1_000_000)
    parts = []
    for chunk in reader:
        chunk.columns = ["loan_seq_num", "dlq_status", "loan_age"]
        chunk["loan_age"] = pd.to_numeric(chunk["loan_age"], errors="coerce")
        early = chunk[chunk["loan_age"] <= 12]
        dlq = pd.to_numeric(early["dlq_status"], errors="coerce")
        dlq.loc[early["dlq_status"] == "RA"] = 99
        parts.append(dlq.groupby(early["loan_seq_num"]).max())
    worst = pd.concat(parts).groupby(level=0).max()
    labels = (worst >= 3).astype(int).rename("default")
    print(year, "loans:", len(labels), "default rate:", round(labels.mean(), 4))
    return labels

if __name__ == "__main__":
    years = range(2005, 2018)
    labels = pd.concat([make_labels(y) for y in years])
    labels.to_frame().to_parquet("data/processed/labels.parquet")
    print("Saved:", labels.shape)