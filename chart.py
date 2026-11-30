import pandas as pd
import matplotlib.pyplot as plt

m = pd.read_csv("country_results.csv")
x_cut = m["access"].median() * 100
y_cut = m["env_score"].median()

fig, ax = plt.subplots(figsize=(11, 7.5))
sc = ax.scatter(m["access"] * 100, m["env_score"], c=m["target_stability"],
                cmap="viridis", vmin=0, vmax=1, alpha=0.85)
fig.colorbar(sc, label="Share of 27 variations selecting the country")
ax.axvline(x_cut, color="black", ls="--", lw=0.8)
ax.axhline(y_cut, color="black", ls="--", lw=0.8)
ax.text(0.02, 0.97, "Main candidates: lower access, higher proxy score",
        transform=ax.transAxes, va="top", fontweight="bold")

# label position (x, y offset) and text alignment
labels = {
    "SLE": (6, 4, "left"),  "COD": (6, 4, "left"),
    "GTM": (-6, 5, "right"), "KHM": (6, -10, "left"),
    "ALB": (8, 3, "left"),  "BOL": (-8, 3, "right"),
    "NPL": (6, 7, "left"),  "NGA": (6, 4, "left"),
}
for code, (dx, dy, align) in labels.items():
    for _, r in m[m["codewb"] == code].iterrows():
        ax.annotate(r["country"], (r["access"] * 100, r["env_score"]),
                    xytext=(dx, dy), textcoords="offset points", ha=align,
                    fontsize=9, fontweight="bold" if code == "NGA" else "normal")

ax.set_ylim(0, 105)
ax.set_xlabel("Adults with an account, 2024 (%)")
ax.set_ylabel("Country environmental proxy score (0-100)")
ax.set_title("Account access and a two-measure environmental proxy")
plt.tight_layout()
plt.savefig("quadrant_chart.png", dpi=200)
plt.show()