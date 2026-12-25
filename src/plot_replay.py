import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

df = pd.read_csv("results/monthly_metrics.csv", dtype={"month": str})
x = pd.to_datetime(df["month"], format="%Y%m")
covid = pd.Timestamp("2020-03-01")

def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.axvline(covid, color=MUTED, linestyle="--", linewidth=1)

def end_label(ax, series, text, color, dy=0):
    ax.plot(x, series, color=color, linewidth=2)
    ax.annotate(text, (x.iloc[-1], series.iloc[-1]), xytext=(6, dy),
                textcoords="offset points", va="center", fontsize=8, color=INK)

def thresholds(ax, levels=((0.1, "watch 0.1"), (0.25, "alert 0.25")), label_x="2019-10-15"):
    label_x = pd.Timestamp(label_x)
    for level, name in levels:
        ax.axhline(level, color=MUTED, linestyle=":", linewidth=1)
        ax.annotate(name, (label_x, level), xytext=(0, 3), textcoords="offset points",
                    fontsize=7, color=MUTED)

fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)

ax = axes[0]
end_label(ax, df["psi_orig_rate"], "orig_rate", BLUE)
thresholds(ax, levels=((0.25, "alert 0.25"),), label_x="2019-01-01")
style(ax, "1. PSI of interest rate: above the alert line every month", "PSI")

ax = axes[1]
end_label(ax, df["psi_pd"], "PD score", BLUE)
end_label(ax, df["psi_loan_purpose"], "loan_purpose", ORANGE, dy=6)
end_label(ax, df["psi_credit_score"], "credit_score", AQUA)
thresholds(ax)
style(ax, "2. PSI of PD score and key features", "PSI")

ax = axes[2]
end_label(ax, df["mean_pd"] * 100, "mean PD", BLUE)
style(ax, "3. Mean PD of new loans: risk of incoming customers fell", "%")

ax = axes[3]
end_label(ax, df["dlq60_rate"] * 100, "60+ day delinquent", BLUE)
end_label(ax, df["forb_rate"] * 100, "in forbearance", ORANGE)
style(ax, "4. Existing loans (2015-2018): forbearance and delinquency surge", "% of active loans")
ax.annotate("COVID-19 (Mar 2020)", (covid, ax.get_ylim()[1] * 0.9), xytext=(-6, 0),
            textcoords="offset points", ha="right", fontsize=8, color=MUTED)

fig.tight_layout()
fig.subplots_adjust(right=0.86)
fig.savefig("results/replay.png", dpi=150)
print("Saved results/replay.png")