"""Three charts, one per sector, written as PNG with matplotlib (Agg backend)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .sectors import RESPONSE_LABELS  # noqa: E402

SIZE = (5.8, 3.9)
DPI = 110
INK = "#1d1a16"
ACC = "#7a3b1d"
GREY = "#8a8478"


def _style(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=12)
    ax.grid(axis="y", color="#e5e0d6", linewidth=0.8)
    ax.set_axisbelow(True)


def retail_chart(totals: pd.DataFrame, path: str) -> None:
    fig, ax = plt.subplots(figsize=SIZE)
    x = pd.to_datetime(totals["week_start"])
    ax.plot(x, totals["units_actual"], color=INK, linewidth=2.2, label="Actual")
    ax.plot(x, totals["model_pred"], color=ACC, linewidth=2.0, label="Regression model")
    ax.plot(x, totals["baseline_pred"], color=GREY, linewidth=1.8, linestyle="--",
            label="Naive: last week's units")
    ax.set_title("Held-out weeks: units per week", fontsize=14, loc="left")
    ax.set_ylabel("Units, all series added", fontsize=12)
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    _style(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def clinic_chart(calibration: pd.DataFrame, base_rate: float, path: str) -> None:
    fig, ax = plt.subplots(figsize=SIZE)
    top = max(calibration["predicted_rate"].max(), calibration["observed_rate"].max()) * 1.15
    ax.plot([0, top], [0, top], color=GREY, linestyle=":", linewidth=1.5, label="Perfect calibration")
    ax.plot(calibration["predicted_rate"], calibration["observed_rate"], "o-", color=ACC,
            linewidth=2.0, markersize=7, label="Model, by tenth of risk")
    ax.axhline(base_rate, color=INK, linestyle="--", linewidth=1.4,
               label=f"Baseline: training rate {base_rate:.1%}")
    ax.set_xlabel("Predicted no-show probability", fontsize=12)
    ax.set_ylabel("Observed no-show rate", fontsize=12)
    ax.set_title("Held-out appointments: predicted vs observed", fontsize=14, loc="left")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def property_chart(rates: pd.DataFrame, path: str) -> None:
    t = rates[rates["factor"] == "First response time"].set_index("level")
    labels = [lab for lab in RESPONSE_LABELS if lab in t.index]
    t = t.loc[labels]
    fig, ax = plt.subplots(figsize=SIZE)
    bars = ax.bar(labels, t["viewing_rate"] * 100, color=ACC, width=0.6)
    for bar, (_, row) in zip(bars, t.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                f"{row['viewing_rate']:.0%}\nn={int(row['n'])}", ha="center", va="bottom", fontsize=11)
    ax.set_ylabel("Viewing within 7 days (%)", fontsize=12)
    ax.set_xlabel("Time to first response", fontsize=12)
    ax.set_title("Training period: viewing rate by response time", fontsize=14, loc="left")
    ax.set_ylim(0, max(t["viewing_rate"] * 100) * 1.35)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
