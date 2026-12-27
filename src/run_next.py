import json
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from monitor import monitor_month, add_jump_flags
from report import build_facts, safe_report, send_alert

STATE = Path("state.json")
LIVE = Path("results/live_metrics.csv")
REPORTS = Path("reports/live")

def load_macro():
    try:
        from macro import get_macro, add_sahm
        macro = add_sahm(get_macro())
        macro.to_csv("results/macro.csv")
        print("FRED: downloaded latest data")
    except Exception as e:
        print(f"FRED unavailable ({type(e).__name__}), using saved macro.csv")
        macro = pd.read_csv("results/macro.csv", index_col=0, dtype={0: str})
    macro.index = macro.index.astype(int)
    return macro

def main():
    load_dotenv()
    data = json.loads(Path("results/monthly_bins.json").read_text())
    months = list(data["months"])
    state = json.loads(STATE.read_text()) if STATE.exists() else {"next_month": months[0]}
    m = state["next_month"]
    if m not in months:
        print("Replay complete. Nothing to do.")
        return

    dlq = add_jump_flags(pd.read_csv("results/portfolio_dlq.csv", index_col=0))
    row = monitor_month(m, data, dlq, load_macro())

    old = pd.read_csv(LIVE, dtype={"month": str}) if LIVE.exists() else pd.DataFrame()
    prev = old.iloc[-1] if len(old) else None
    facts = build_facts(pd.Series(row), prev)
    report = safe_report(facts)

    # Save everything only after all steps above succeeded
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"{m}.md").write_text(report)
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(LIVE, index=False)
    i = months.index(m)
    state["next_month"] = months[i + 1] if i + 1 < len(months) else "done"
    STATE.write_text(json.dumps(state))
    sent = send_alert(facts)
    print(f"Processed {m} | alert: {row['alert']} | discord: {sent} | next: {state['next_month']}")

if __name__ == "__main__":
    main()
