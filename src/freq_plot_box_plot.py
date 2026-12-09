from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# load benchmark results
df = pd.read_csv("results/fourier_mellin/benchmark.csv")

# retain completed registrations
df = df[df["status"] == "completed"]

# create output directory
output_dir = Path("results/figures")
output_dir.mkdir(parents=True, exist_ok=True)

# extract RMSE values
before = df["rmse_before"]
after = df["rmse_after"]

# plot RMSE distributions
fig, ax = plt.subplots(figsize=(3.5, 3))

# per https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.boxplot.html
ax.boxplot([before, after], tick_labels=["Before", "Fourier-Mellin"], widths=0.5, showmeans=True)

ax.set_yscale("log")
ax.set_ylabel("Landmark RMSE (pixels)")
ax.grid(axis="y", linestyle="--", alpha=0.4)

ax.legend(handles=[Line2D([0], [0], color="tab:orange", label="Median"),
                   Line2D([0], [0], color="tab:green", marker="^",
                   linestyle="None", label="Mean")], fontsize=8, loc="upper left")

plt.tight_layout()

fig.savefig(output_dir / "rmse_distribution.png", dpi=300, bbox_inches="tight")

plt.close(fig)