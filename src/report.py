import json
import os
import re
from pathlib import Path
import anthropic
import pandas as pd
import requests
from dotenv import load_dotenv

MODEL = "claude-haiku-5-5"

SYSTEM = """You are a credit risk analyst at a bank. Write a monthly monitoring report for a
mortgage PD model using ONLY the facts in the JSON provided.
Rules:
- Never invent numbers. Copy numbers exactly as written in the JSON, including the % sign.
- Alerts: score_alert = PD score PSI >= 0.25 (model drift). credit_alert = 60+ day delinquency
  or forbearance rate jumped to 2x its trailing 12-month average. macro_alert = Sahm rule triggered.
- watch_features are input features with PSI >= 0.25. They are diagnostics, not alerts.
- If a field is missing or null, say it is not available. Do not guess it.
Structure (markdown):
## Summary (one sentence, start with ALERT or NO ALERT)
## Key changes
## Possible causes (label each as a hypothesis)
## Recommended actions
Under 250 words."""

def pct(x):
    return None if pd.isna(x) else f"{x * 100:.2f}%"

def build_facts(row, prev=None):
    facts = {
        "month": row["month"],
        "alerts": {k: bool(row[k]) for k in ["score_alert", "credit_alert", "macro_alert"]},
        "new_loans": int(row["n_loans"]),
        "mean_pd_new_loans": pct(row["mean_pd"]),
        "psi_pd_score": round(float(row["psi_pd"]), 3),
        "delinquency_60plus": pct(row["dlq60_rate"]),
        "forbearance": pct(row["forb_rate"]),
        "unemployment_prev_month": None if pd.isna(row.get("unrate")) else f"{row['unrate']:.1f}%",
        "watch_features": [] if pd.isna(row["watch_features"]) else row["watch_features"].split(","),
        "feature_psi": {k[4:]: round(float(v), 3) for k, v in row.items()
                        if k.startswith("psi_") and k != "psi_pd"},
    }
    if prev is not None:
        facts["prev_month"] = {
            "mean_pd_new_loans": pct(prev["mean_pd"]),
            "delinquency_60plus": pct(prev["dlq60_rate"]),
            "forbearance": pct(prev["forb_rate"]),
        }
    return facts

def num(s):
    return None if s is None else float(str(s).rstrip("%"))

def change(label, key, facts):
    now = facts.get(key)
    before = facts.get("prev_month", {}).get(key)
    return f"| {label} | {now if now is not None else 'n/a'} | {before if before is not None else 'n/a'} |"

def template_report(facts):
    a = facts["alerts"]
    active = [k.replace("_alert", "") for k, v in a.items() if v]
    prev = facts.get("prev_month", {})

    headline = []
    if a["credit_alert"]:
        headline.append(f"Forbearance {prev.get('forbearance', 'n/a')} -> {facts['forbearance']}, "
                        f"60+ day delinquency {prev.get('delinquency_60plus', 'n/a')} -> {facts['delinquency_60plus']}")
    if a["macro_alert"]:
        headline.append(f"Sahm rule triggered (unemployment {facts['unemployment_prev_month']})")
    if a["score_alert"]:
        headline.append(f"PD score PSI {facts['psi_pd_score']}")
    summary = (f"**ALERT ({', '.join(active)}).** " + "; ".join(headline) + "."
               if active else "**NO ALERT.** No alert thresholds were crossed.")

    watch = facts["watch_features"]
    watch_text = (", ".join(f"{w} ({facts['feature_psi'][w]})" for w in watch)
                  if watch else "none")

    notes = []
    if a["credit_alert"] and not a["score_alert"]:
        notes.append("Stress is appearing in existing loans while new-loan PD scores are stable, "
                     "so the risk is coming from the current portfolio, not from a change in new customers.")
    if a["macro_alert"] and not a["credit_alert"]:
        notes.append("Delinquency is no longer jumping, but the Sahm rule shows the economy is still weak. "
                     f"Delinquency remains at {facts['delinquency_60plus']}.")
    pd_now, pd_before = num(facts["mean_pd_new_loans"]), num(prev.get("mean_pd_new_loans"))
    if watch and pd_before is not None and pd_now <= pd_before:
        notes.append("Some features shifted, but mean PD of new loans did not rise, "
                     "so the shift points to a different (not riskier) customer mix.")
    if not notes:
        notes.append("No rule-based observation this month.")

    actions = []
    if a["credit_alert"]:
        actions.append("Review forbearance and delinquent loans by segment; check loss provisions.")
    if a["macro_alert"]:
        actions.append("Run a stress scenario with higher unemployment.")
    if a["score_alert"]:
        actions.append("Escalate for model review: PD score distribution has shifted.")
    if watch:
        actions.append(f"Investigate the drivers of shifted features: {', '.join(watch)}.")
    if not actions:
        actions.append("Continue routine monitoring.")

    lines = [
        "## Summary", summary, "",
        "## Key changes",
        "| Metric | This month | Last month |", "| --- | --- | --- |",
        change("Forbearance", "forbearance", facts),
        change("60+ day delinquency", "delinquency_60plus", facts),
        change("Mean PD (new loans)", "mean_pd_new_loans", facts),
        f"| PD score PSI | {facts['psi_pd_score']} | |",
        f"| Unemployment (prev. month) | {facts['unemployment_prev_month'] or 'n/a'} | |",
        "", f"**Watch features (PSI >= 0.25):** {watch_text}", "",
        "## Rule-based observations", *[f"- {n}" for n in notes], "",
        "## Recommended actions", *[f"- {x}" for x in actions],
    ]
    return "\n".join(lines) + "\n"

def write_report(facts):
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=MODEL,
        max_tokens=800,
        system=SYSTEM,
        messages=[{"role": "user", "content": json.dumps(facts, indent=2)}],
    )
    return msg.content[0].text

def unknown_numbers(text, facts):
    allowed = json.dumps(facts)
    return sorted({n for n in re.findall(r"\d+\.\d+", text) if n not in allowed})

def safe_report(facts):
    title = f"# Monitoring report {facts['month']}\n\n"
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return title + "*Template report (no LLM key set).*\n\n" + template_report(facts)
    try:
        text = write_report(facts)
        bad = unknown_numbers(text, facts)
        if bad:
            text = f"> ⚠️ Needs review: numbers not in source data: {', '.join(bad)}\n\n" + text
        return title + "*LLM report.*\n\n" + text
    except Exception as e:
        return (title + f"*Template report (LLM unavailable: {type(e).__name__}).*\n\n"
                + template_report(facts))

def send_alert(facts):
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    active = [k for k, v in facts["alerts"].items() if v]
    if not url or not active:
        return False
    text = (f"**[Credit Risk Alert] {facts['month']}**\n"
            f"Alerts: {', '.join(active)}\n"
            f"Forbearance: {facts['forbearance']} | 60+ day delinquency: {facts['delinquency_60plus']}\n"
            f"PD score PSI: {facts['psi_pd_score']}")
    requests.post(url, json={"content": text}, timeout=10)
    return True

if __name__ == "__main__":
    load_dotenv()
    Path("reports").mkdir(exist_ok=True)
    df = pd.read_csv("results/monthly_metrics.csv", dtype={"month": str})
    prev = None
    for _, row in df.iterrows():
        facts = build_facts(row, prev)
        Path(f"reports/{facts['month']}.md").write_text(safe_report(facts))
        sent = send_alert(facts)
        print(facts["month"], "alert sent" if sent else "")
        prev = row
