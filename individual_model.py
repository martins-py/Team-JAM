import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MICRO = "findex_data.csv"
COUNTRY = "GlobalFindexDatabase2025.csv"

PERSON = ["female", "age", "educ", "inc_q", "emp_in", "urbanicity"]
DIGITAL = ["internet_use", "con1"]  # con1: check its meaning in the data dictionary
# Everything else is left out. Payment, saving, borrowing and account answers
# overlap with, or follow from, the thing we are predicting.


def read(path, **kw):
    def in_pieces(**extra):
        with pd.read_csv(path, chunksize=10000, **kw, **extra) as parts:
            return pd.concat(parts, ignore_index=True)

    try:
        return in_pieces()
    except UnicodeDecodeError:
        return in_pieces(encoding="latin-1")

# ---------- 1. Load only the columns we need ----------
df = read(MICRO, usecols=["economycode", "regionwb", "wgt", "account"] + PERSON + DIGITAL)
df = df[df["account"].isin([0, 1]) & (df["wgt"] > 0)].reset_index(drop=True)

fx = read(COUNTRY, usecols=["codewb", "year", "group2", "incomegroupwb24", "account_t_d"])
fx = fx[fx["year"] == 2024]
income = (fx.dropna(subset=["incomegroupwb24"]).drop_duplicates("codewb")
          .set_index("codewb")["incomegroupwb24"])
df["income_group"] = df["economycode"].map(income)
print(f"Adults: {len(df):,} | economies: {df['economycode'].nunique()} | "
      f"weighted account rate in pooled sample: {np.average(df['account'], weights=df['wgt']):.3f}")

# ---------- 2. Check target, weights and gender code against country file ----------
tmp = df.assign(wa=df["account"] * df["wgt"])


def rates(frame):
    s = frame.groupby("economycode")[["wa", "wgt"]].sum()
    return s["wa"] / s["wgt"]


print("\nCHECK: average gap between microdata and country file (should be near 0)")
for label, sub, grp in [("all adults", tmp, "all"),
                        ("female == 1 vs women", tmp[tmp["female"] == 1], "women"),
                        ("female == 1 vs men", tmp[tmp["female"] == 1], "men")]:
    ref = fx[fx["group2"] == grp].dropna(subset=["codewb"]).drop_duplicates("codewb")
    gap = (rates(sub) - ref.set_index("codewb")["account_t_d"]).abs().dropna()
    print(f"  {label:24s} {gap.mean() * 100:.2f} points ({len(gap)} economies)")

# ---------- 3. Train and test on unseen economies ----------
cat_context = ["regionwb", "income_group"]
base_cols = PERSON + cat_context
all_cols = base_cols + DIGITAL

for c in all_cols:
    if c != "age":
        df[c] = df[c].astype(str)  # codes are categories; missing is its own category

y = df["account"].astype(int)
w = df["wgt"]
folds = list(GroupKFold(n_splits=5).split(df, y, df["economycode"]))


def build(model, cols):
    cats = [c for c in cols if c != "age"]
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats),
        ("age", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), ["age"])])
    return Pipeline([("prep", prep), ("model", model)])


def boosting():
    # Early stopping is off: its internal split would mix economies.
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=250,
                                          min_samples_leaf=100, early_stopping=False,
                                          random_state=42)


def within_auc(p):
    scores = []
    for _, i in df.groupby("economycode").indices.items():
        if y.iloc[i].value_counts().reindex([0, 1], fill_value=0).min() >= 20:
            scores.append(roc_auc_score(y.iloc[i], p[i], sample_weight=w.iloc[i]))
    return np.median(scores), len(scores)


def evaluate(name, make, cols):
    p = np.zeros(len(df))
    for tr, te in folds:
        m = build(make(), cols)
        m.fit(df.iloc[tr][cols], y.iloc[tr], model__sample_weight=w.iloc[tr])
        p[te] = m.predict_proba(df.iloc[te][cols])[:, 1]
    wa, n = within_auc(p)
    print(f"{name:34s} AUC={roc_auc_score(y, p, sample_weight=w):.3f}  "
          f"within-economy AUC={wa:.3f} ({n})  "
          f"PR-AUC no account={average_precision_score(1 - y, 1 - p, sample_weight=w):.3f}  "
          f"Brier={brier_score_loss(y, p, sample_weight=w):.3f}  "
          f"log loss={log_loss(y, p, sample_weight=w):.3f}")
    return p


print("\n5-fold results on economies the model has not seen")
evaluate("Baseline", lambda: DummyClassifier(strategy="prior"), base_cols)
evaluate("Logistic, personal + context", lambda: LogisticRegression(max_iter=2000), base_cols)
pred = evaluate("Boosting, personal + context", boosting, base_cols)
evaluate("Boosting, + digital access", boosting, all_cols)
# The main model (set in advance) is boosting WITHOUT digital access.

# ---------- 4. Can it help find adults without accounts? ----------
order = np.argsort(pred, kind="stable")
cum = np.cumsum(w.to_numpy()[order]) / w.sum()
low = order[cum <= 0.20]
without = 1 - y.to_numpy()
overall = np.average(without, weights=w)
found = np.average(without[low], weights=w.iloc[low])
captured = (without[low] * w.to_numpy()[low]).sum() / (without * w.to_numpy()).sum()
print(f"\nLowest-scored 20% (weighted): {found:.1%} have no account, "
      f"against {overall:.1%} overall. This group holds {captured:.1%} of all "
      "adults without accounts in the pooled sample.")

# ---------- 5. What does the model rely on? ----------
imps = []
rng = np.random.default_rng(42)
for tr, te in folds:
    m = build(boosting(), base_cols)
    m.fit(df.iloc[tr][base_cols], y.iloc[tr], model__sample_weight=w.iloc[tr])
    s = rng.choice(te, size=min(5000, len(te)), replace=False)
    r = permutation_importance(m, df.iloc[s][base_cols], y.iloc[s], sample_weight=w.iloc[s],
                               scoring="neg_log_loss", n_repeats=3, random_state=42)
    imps.append(r.importances_mean)
imp = pd.Series(np.mean(imps, axis=0), index=base_cols).sort_values(ascending=False)
print("\nPredictive importance (rise in log loss when shuffled; not cause):")
print(imp.round(4))
imp.to_csv("individual_importance.csv")

# ---------- 6. Fairness check ----------
rows = []
for col in ["female", "inc_q", "urbanicity", "educ", "regionwb"]:
    for value, i in df.groupby(col).indices.items():
        if y.iloc[i].nunique() < 2 or len(i) < 200:
            continue
        ww = w.iloc[i]
        actual = np.average(y.iloc[i], weights=ww)
        predicted = np.average(pred[i], weights=ww)
        rows.append({"variable": col, "group_code": value, "n": len(i),
                     "actual_rate": actual, "predicted_rate": predicted,
                     "error_in_rate": predicted - actual,
                     "auc": roc_auc_score(y.iloc[i], pred[i], sample_weight=ww),
                     "brier": brier_score_loss(y.iloc[i], pred[i], sample_weight=ww)})
fair = pd.DataFrame(rows)
fair.to_csv("fairness_by_group.csv", index=False)
print("\nPerformance by group:")
print(fair.round(3).to_string(index=False))

# ---------- 7. Calibration chart ----------
bins = np.minimum((pred * 10).astype(int), 9)
pts = []
for b in range(10):
    i = np.where(bins == b)[0]
    if len(i) >= 100:
        pts.append((np.average(pred[i], weights=w.iloc[i]),
                    np.average(y.iloc[i], weights=w.iloc[i])))
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Perfect calibration")
ax.plot(*zip(*pts), "o-", label="Model, unseen economies")
ax.set_xlabel("Predicted probability of having an account")
ax.set_ylabel("Observed share with an account")
ax.set_title("Do the predicted probabilities match reality?")
ax.legend()
plt.tight_layout()
plt.savefig("calibration_chart.png", dpi=200)
print("\nSaved individual_importance.csv, fairness_by_group.csv, calibration_chart.png")