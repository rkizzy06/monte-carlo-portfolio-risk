"""The four charts. Each function saves one PNG to results/."""
import matplotlib
matplotlib.use("Agg")  # draw to files; no screen needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#dc3c3d"
GRAY, GRID, MUTED = "#666666", "#e7e7e7", "#b5b5b5"
PERCENT = PercentFormatter(1, decimals=0)

plt.rcParams.update({
    "axes.edgecolor": GRID, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY,
    "legend.frameon": False, "savefig.dpi": 200, "figure.constrained_layout.use": True,
})


def save(fig, name):
    fig.savefig(f"results/{name}.png")
    plt.close(fig)


def path_fan(sim):
    """Percentile bands at each day, with a few single paths for scale."""
    days = np.arange(sim.portfolio.shape[1])
    p5, p25, p50, p75, p95 = np.quantile(sim.portfolio, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(days, sim.portfolio[:30:2].T, color=MUTED, lw=0.6, alpha=0.7)  # skip mirror paths
    ax.fill_between(days, p5, p95, color=BLUE, alpha=0.15, lw=0, label="5th to 95th percentile")
    ax.fill_between(days, p25, p75, color=BLUE, alpha=0.30, lw=0, label="25th to 75th percentile")
    ax.plot(days, p50, color=BLUE, lw=2, label="Median")
    ax.axhline(1, color=GRAY, lw=1.2, ls=(0, (6, 4)))
    for q, name in ((p5, "5th"), (p50, "Median"), (p95, "95th")):
        ax.annotate(f"{name} {q[-1]:.2f}", (days[-1], q[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=GRAY)
    ax.set(title="Simulated one-year portfolio value (GBM, historical drift)",
           xlabel="Trading day", ylabel="Value of 1 invested", xlim=(0, 252))
    ax.legend(loc="upper left")
    save(fig, "path_fan")


def histograms(sims, drawdowns):
    """One-year return and maximum drawdown, one outline per model."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    colors = dict(zip(sims, (BLUE, ORANGE, AQUA)))
    for name, sim in sims.items():
        style = dict(histtype="step", color=colors[name], lw=1.8, density=True, label=name)
        axes[0].hist(sim.portfolio[:, -1] - 1, bins=np.linspace(-0.5, 1.2, 86), **style)
        axes[1].hist(drawdowns[name], bins=np.linspace(0, 0.45, 91), **style)
    axes[0].axvline(0, color=GRAY, lw=1.2, ls=(0, (6, 4)))
    axes[0].set(title="One-year return", xlabel="Return")
    axes[1].set(title="Maximum drawdown", xlabel="Largest fall from a peak")
    for ax in axes:
        ax.xaxis.set_major_formatter(PERCENT)
        ax.set_yticks([])
        ax.set_ylabel("Density")
        ax.grid(axis="y", visible=False)
        # Draw line keys instead of the empty boxes that step histograms give.
        ax.legend(handles=[plt.Line2D([], [], color=c, lw=2, label=n) for n, c in colors.items()],
                  loc="upper right")
    save(fig, "histograms")


def stress_heatmap(grid):
    blues = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#338ced", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    image = ax.imshow(grid, cmap=blues, aspect="auto", vmin=0)
    for i, row in enumerate(grid.to_numpy()):
        for j, value in enumerate(row):
            dark = value > 0.5 * grid.to_numpy().max()
            ax.text(j, i, f"{value:.1%}", ha="center", va="center",
                    color="white" if dark else "#191919")
    ax.set_xticks(range(grid.shape[1]), [f"x{m:g}" for m in grid.columns])
    ax.set_yticks(range(grid.shape[0]), [f"{k:.0%}" for k in grid.index])
    ax.set_xticks(np.arange(grid.shape[1] - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(grid.shape[0] - 1) + 0.5, minor=True)
    ax.grid(False)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    ax.set(title="One-year 95% VaR under stress (GBM)", xlabel="Volatility multiple",
           ylabel="Correlations moved toward 1 by")
    fig.colorbar(image, format=PERCENT, label="Loss, share of portfolio").outline.set_visible(False)
    save(fig, "stress_heatmap")


def backtest_chart(dates, forecasts, losses, models=("GBM", "Filtered historical")):
    """Daily returns against the 99% VaR line, breaches marked. One panel per model."""
    fig, axes = plt.subplots(len(models), 1, figsize=(11, 7.5), sharex=True, sharey=True)
    for ax, model in zip(axes, models):
        var = forecasts[model][:, 1, 0]
        breach = losses > var
        ax.plot(dates, -losses, color=MUTED, lw=0.5, label="Daily return")
        ax.plot(dates, -var, color=BLUE, lw=1.3, label="99% VaR forecast, shown as a return")
        ax.scatter(dates[breach], -losses[breach], s=16, color=RED, edgecolor="white",
                   lw=0.4, zorder=3, label="Breach")
        ax.set(title=f"{model}: {breach.sum()} breaches, {0.01 * len(losses):.0f} expected",
               ylabel="One-day return")
        ax.yaxis.set_major_formatter(PERCENT)
        ax.margins(x=0.01)
    axes[0].legend(loc="lower right", ncols=3)  # empty area, clear of the 2020 spike
    save(fig, "backtest")
