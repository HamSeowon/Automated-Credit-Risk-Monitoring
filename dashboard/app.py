from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "results/live_metrics.csv"
REPORTS = ROOT / "reports/live"

st.set_page_config(page_title="Credit Risk Monitor", layout="wide")
st.title("Automated Credit Risk Monitoring")
st.caption("Mortgage PD model monitored month by month. Replaying 2019-2020 (one simulated month per run).")

if not LIVE.exists():
    st.info("No months processed yet. The first scheduled run will add one.")
    st.stop()

df = pd.read_csv(LIVE, dtype={"month": str})
df["date"] = pd.to_datetime(df["month"], format="%Y%m")
df = df.set_index("date")
latest = df.iloc[-1]

active = [k.replace("_alert", "") for k in ["score_alert", "credit_alert", "macro_alert"] if latest[k]]
status = f"ALERT ({', '.join(active)})" if active else "No alert"
st.subheader(f"Latest month: {latest['month']}  |  {status}")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Forbearance", f"{latest['forb_rate']:.2%}")
c2.metric("60+ day delinquency", f"{latest['dlq60_rate']:.2%}")
c3.metric("Mean PD (new loans)", f"{latest['mean_pd']:.2%}")
c4.metric("Unemployment (prev. month)", "n/a" if pd.isna(latest.get("unrate")) else f"{latest['unrate']:.1f}%")

st.markdown("#### Existing loans: forbearance and delinquency (%)")
st.line_chart(df[["forb_rate", "dlq60_rate"]].mul(100)
              .rename(columns={"forb_rate": "Forbearance", "dlq60_rate": "60+ day delinquency"}))

st.markdown("#### Drift: PSI of the PD score (alert at 0.25)")
st.line_chart(df[["psi_pd"]].rename(columns={"psi_pd": "PD score PSI"}))

psi_cols = [c for c in df.columns if c.startswith("psi_") and c != "psi_pd"]
picked = st.multiselect("Feature PSI (diagnostics)", psi_cols,
                        default=[c for c in ["psi_rate_spread", "psi_loan_purpose"] if c in psi_cols])
if picked:
    st.line_chart(df[picked])

st.markdown("#### Alert history")
st.dataframe(df[["month", "score_alert", "credit_alert", "macro_alert", "watch_features"]].iloc[::-1],
             hide_index=True, width="stretch")

st.markdown("#### Monthly report")
month = st.selectbox("Month", df["month"].iloc[::-1])
report = REPORTS / f"{month}.md"
st.markdown(report.read_text() if report.exists() else "Report not found.")
