import sys
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

FINDEX = "GlobalFindexDatabase2025.csv"
IMF = "imf_data.csv"
YEARS = [str(y) for y in range(2010, 2026)]

# IMF text searches. If a search matches several series, the script lists them
# and stops. Copy the one you want (the part after the country code) into CHOSEN.
WANTED = {
    "water_eff": "Irrigated agriculture water use efficiency",
    "forest_share": "Share of forest land",
}
CHOSEN = {"water_eff": None, "forest_share": None}

# ---------- 1. Findex: real economies only ----------
df = pd.read_csv(FINDEX, low_memory=False)
# Aggregate rows (World, regions...) usually lack a region or income group.
df = df.dropna(subset=["codewb", "regionwb24_hi", "incomegroupwb24", "account_t_d"]).copy()
print("CHECK: no regional or income aggregates should appear in this list:")
print(sorted(df["countrynewwb"].unique()))

# ---------- 2. Model without leakage ----------
# Left out: mobileaccount (part of the target) and saving, borrowing and
# merchant payments (they overlap with, or follow from, having an account).
context = ["year"]
cats = ["incomegroupwb24", "regionwb24_hi", "group2"]
feature_sets = {
    "context only": context + cats,
    "context + internet": context + ["internet"] + cats,
}


def build(est, cols):
    enc = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats)],
        remainder="passthrough")
    return make_pipeline(enc, est)


y = df["account_t_d"]
groups = df["codewb"]
# Every row of a country stays in the same fold.
folds = list(GroupKFold(n_splits=5).split(df, y, groups))


def evaluate(name, est, cols):
    pred = np.zeros(len(df))
    for tr, te in folds:
        # Ridge cannot take missing values; fill them from the training fold only.
        fill = df.iloc[tr][cols].median(numeric_only=True)
        Xtr, Xte = df.iloc[tr][cols], df.iloc[te][cols]
        if isinstance(est, Ridge):
            Xtr, Xte = Xtr.fillna(fill), Xte.fillna(fill)
        model = build(est, cols).fit(Xtr, y.iloc[tr])
        pred[te] = model.predict(Xte)
    print(f"{name:38s} R2={r2_score(y, pred):.3f}  "
          f"MAE={mean_absolute_error(y, pred) * 100:.1f} points")


print("\n5-fold results on countries the model has not seen:")
evaluate("Baseline: predict the average", DummyRegressor(), feature_sets["context only"])
for label, cols in feature_sets.items():
    evaluate(f"Ridge, {label}", Ridge(), cols)
    evaluate(f"Boosting, {label}", HistGradientBoostingRegressor(random_state=42), cols)

cols = feature_sets["context + internet"]
imps = []
for tr, te in folds:
    model = build(HistGradientBoostingRegressor(random_state=42), cols)
    model.fit(df.iloc[tr][cols], y.iloc[tr])
    r = permutation_importance(model, df.iloc[te][cols], y.iloc[te],
                               n_repeats=5, random_state=42)
    imps.append(r.importances_mean)
print("\nPredictive importance (association, not cause):")
print(pd.Series(np.mean(imps, axis=0), index=cols).sort_values(ascending=False).round(3))

# ---------- 3. IMF: exactly one series per measure ----------
base = ["COUNTRY", "SERIES_CODE", "INDICATOR", "FREQUENCY"]
parts = []
for chunk in pd.read_csv(IMF, usecols=lambda c: c in base or c in YEARS,
                         dtype=str, chunksize=20_000):
    chunk = chunk[chunk["FREQUENCY"] == "Annual"]
    for key, text in WANTED.items():
        sub = chunk[chunk["INDICATOR"].str.contains(text, case=False, na=False, regex=False)]
        if len(sub):
            parts.append(sub.assign(key=key))
raw = pd.concat(parts, ignore_index=True)
split = raw["SERIES_CODE"].str.split(".", n=1)
raw["iso3"], raw["series"] = split.str[0], split.str[1]

ambiguous = False
for key in WANTED:
    found = raw[raw["key"] == key]
    if CHOSEN[key]:
        raw = raw[(raw["key"] != key) | (raw["series"] == CHOSEN[key])]
    elif found["series"].nunique() != 1:
        ambiguous = True
        print(f"\n'{key}' matched {found['series'].nunique()} series:")
        print(found[["series", "INDICATOR"]].drop_duplicates("series").to_string(index=False))
if ambiguous:
    sys.exit("\nFill in CHOSEN at the top of the script, then run it again.")

for key in WANTED:
    if not (raw["key"] == key).any():
        sys.exit(f"No data for '{key}'. Check WANTED and CHOSEN.")
if raw.duplicated(["iso3", "key"]).any():
    sys.exit("Some countries still have more than one row per measure.")

long = raw.melt(id_vars=["iso3", "key"], value_vars=[c for c in raw.columns if c in YEARS],
                var_name="year", value_name="value")
long["value"] = pd.to_numeric(long["value"], errors="coerce")
latest = (long.dropna(subset=["value"]).sort_values(["iso3", "key", "year"])
          .groupby(["iso3", "key"], as_index=False).tail(1))
print("\nLatest data year per measure:")
print(latest.groupby("key")["year"].agg(["min", "max", "count"]))
env = latest.pivot(index="iso3", columns="key", values="value")

# ---------- 4. Country screen ----------
fx24 = df[df["year"] == 2024]
acc = fx24[fx24["group2"] == "all"][["countrynewwb", "codewb", "account_t_d"]].rename(
    columns={"countrynewwb": "country", "account_t_d": "access"})
g = fx24[fx24["group2"].isin(["men", "women"])].pivot_table(
    index="codewb", columns="group2", values="account_t_d")
acc = acc.merge((g["men"] - g["women"]).rename("gender_gap"),
                left_on="codewb", right_index=True, how="left")

# Only countries with BOTH measures, so every score means the same thing.
m = acc.merge(env, left_on="codewb", right_index=True).dropna(subset=list(WANTED))
for c in WANTED:
    m[c + "_pct"] = m[c].rank(pct=True) * 100
m["env_score"] = m[[c + "_pct" for c in WANTED]].mean(axis=1)


def is_target(score, q_access=0.5, q_score=0.5):
    return (m["access"] < m["access"].quantile(q_access)) & \
           (score >= score.quantile(q_score))


# Robustness: vary both cut-offs and the weight given to water efficiency.
runs = []
for qa in (0.4, 0.5, 0.6):
    for qs in (0.4, 0.5, 0.6):
        for w in (0.25, 0.5, 0.75):
            score = w * m["water_eff_pct"] + (1 - w) * m["forest_share_pct"]
            runs.append(is_target(score, qa, qs))
m["target_stability"] = np.mean(runs, axis=0)
m["target_main"] = is_target(m["env_score"])
m.to_csv("country_results.csv", index=False)

print("\nCountries with both measures:", len(m))
print("\nCandidate countries, most stable first (1.0 = selected in all 27 variations):")
show = ["country", "access", "env_score", "target_stability", "gender_gap"]
print(m[m["target_main"]].sort_values(["target_stability", "access"], ascending=[False, True])
      [show].round(2).to_string(index=False))
print("\nNigeria:")
ng = m[m["codewb"] == "NGA"]
print(ng[show + ["target_main"]].round(2).to_string(index=False) if len(ng)
      else "Not included: a measure or 2024 access value is missing.")

# ---------- 5. Chart ----------
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10, 7))
sc = ax.scatter(m["access"] * 100, m["env_score"], c=m["target_stability"],
                cmap="viridis", alpha=0.85)
fig.colorbar(sc, label="Share of 27 variations selecting the country")
ax.axvline(m["access"].median() * 100, color="black", ls="--", lw=0.8)
ax.axhline(m["env_score"].median(), color="black", ls="--", lw=0.8)
label = m[(m["target_main"] & (m["target_stability"] >= 0.99)) | (m["codewb"] == "NGA")]
for _, r in label.iterrows():
    ax.annotate(r["country"], (r["access"] * 100, r["env_score"]),
                xytext=(5, 4), textcoords="offset points", fontsize=8)
ax.set_xlabel("Adults with an account, 2024 (%)")
ax.set_ylabel("Country environmental proxy score (0-100)")
ax.set_title("Account access and a two-measure environmental proxy")
plt.tight_layout()
plt.savefig("quadrant_chart.png", dpi=150)
print("\nSaved country_results.csv and quadrant_chart.png")