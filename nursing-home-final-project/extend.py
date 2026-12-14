# final project: why do some low-rated nursing homes stay full?
# run cluster.py first
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import BallTree
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, adjusted_rand_score
from sklearn.inspection import permutation_importance
from sklearn.cluster import KMeans

os.makedirs("figures", exist_ok=True)
df = pd.read_csv("output/facilities_with_clusters.csv", low_memory=False)

# --- homes within X miles ---
coords = np.radians(df[["Latitude", "Longitude"]].values)
tree = BallTree(coords, metric="haversine")
beds = df["beds"].values
res = df["residents"].values
good = (df["overall"] >= 4).values


def nearby(miles):
    groups = tree.query_radius(coords, r=miles / 3958.8)
    rows = []
    for i, near in enumerate(groups):
        near = near[near != i]  # don't count the home itself
        b = beds[near].sum()
        if b == 0:
            rows.append([0, np.nan, np.nan])
        else:
            open_good = (beds[near] - res[near])[good[near]].clip(min=0).sum()
            rows.append([len(near), res[near].sum() / b, open_good / b])
    return pd.DataFrame(rows, columns=["n_nearby", "nearby_occ", "good_open_share"])


df = pd.concat([df, nearby(15)], axis=1)

# --- yes/no columns ---
con_states = ("AL AK AR CT DE FL GA HI IL IA KY LA ME MD MA MI MS MO MT NE NH NV NJ NY NC "
              "OH OK OR RI SC TN VT VA WA WV WI DC IN").split()
df["con"] = df["state"].isin(con_states).astype(int)
df["urban_y"] = (df["urban"] == "Y").astype(int)
df["for_profit"] = df["ownership"].str.startswith("For profit").astype(int)
df["in_chain"] = df["chain"].notna().astype(int)
df["ccrc_y"] = (df["ccrc"] == "Y").astype(int)
df["no_nearby"] = (df["n_nearby"] == 0).astype(int)

# --- low-rated homes: cluster 3 (full) vs cluster 0 (empty) ---
low = df[df["cluster"].isin([0, 3])].copy()
low["full"] = (low["cluster"] == 3).astype(int)
low["nearby_occ"] = low["nearby_occ"].fillna(low["nearby_occ"].median())
low["good_open_share"] = low["good_open_share"].fillna(low["good_open_share"].median())
low["log_nearby"] = np.log1p(low["n_nearby"])
print("Low-rated homes:", len(low), "share full:", round(low["full"].mean(), 3))

features = ["nearby_occ", "good_open_share", "log_nearby", "no_nearby",
            "con", "urban_y", "for_profit", "in_chain", "ccrc_y"]
X = low[features]
y = low["full"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)

models = {
    "Baseline": DummyClassifier(strategy="most_frequent"),
    "CON law only": LogisticRegression(),
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random forest": RandomForestClassifier(n_estimators=500, min_samples_leaf=10, random_state=42),
}
results = []
for name, model in models.items():
    cols = ["con"] if name == "CON law only" else features
    cv_auc = cross_val_score(model, X_train[cols], y_train, cv=cv, scoring="roc_auc").mean()
    model.fit(X_train[cols], y_train)
    pred = model.predict(X_test[cols])
    prob = model.predict_proba(X_test[cols])[:, 1]
    results.append([name, cv_auc, roc_auc_score(y_test, prob), accuracy_score(y_test, pred),
                    precision_score(y_test, pred), recall_score(y_test, pred)])
results = pd.DataFrame(results, columns=["model", "cv_auc", "test_auc", "accuracy", "precision", "recall"]).round(3)
results.to_csv("output/model_results.csv", index=False)
print(results)

rf = models["Random forest"]
imp = permutation_importance(rf, X_test, y_test, scoring="roc_auc", n_repeats=20, random_state=42)
imp = pd.Series(imp.importances_mean, index=features).sort_values(ascending=False).round(3)
imp.to_csv("output/feature_importance.csv")
print(imp)

# --- checks ---
for seed in [1, 7, 21, 99, 123]:
    a, b, c, d = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    m = RandomForestClassifier(n_estimators=500, min_samples_leaf=10, random_state=seed).fit(a, c)
    print("seed", seed, "test AUC", round(roc_auc_score(d, m.predict_proba(b)[:, 1]), 3))

for miles in [5, 10, 15, 25]:
    f = nearby(miles).loc[low.index]
    Xr = X.copy()
    Xr["nearby_occ"] = f["nearby_occ"].fillna(f["nearby_occ"].median())
    Xr["good_open_share"] = f["good_open_share"].fillna(f["good_open_share"].median())
    Xr["log_nearby"] = np.log1p(f["n_nearby"])
    Xr["no_nearby"] = (f["n_nearby"] == 0).astype(int)
    rf2 = RandomForestClassifier(n_estimators=300, min_samples_leaf=10, random_state=42)
    print(miles, "miles CV AUC", round(cross_val_score(rf2, Xr, y, cv=cv, scoring="roc_auc").mean(), 3))

cluster_cols = ["occupancy", "log_beds", "log_residents", "nurse_hours", "rn_hours", "turnover",
                "overall", "health", "qm", "log_health_score", "log_fines"]
Xc = StandardScaler().fit_transform(df[cluster_cols])
for seed in [1, 7, 123, 2024]:
    lab = KMeans(4, n_init=10, random_state=seed).fit_predict(Xc)
    print("k=4 seed", seed, "ARI", round(adjusted_rand_score(df["cluster"], lab), 3))
for k in [3, 5]:
    lab = KMeans(k, n_init=10, random_state=42).fit_predict(Xc)
    print("k =", k)
    print(pd.crosstab(df["cluster"], lab, normalize="index").round(2))

# --- answer ---
low["market"] = pd.qcut(low["nearby_occ"].rank(method="first"), 4,
                        labels=["Loosest 25%", "2nd", "3rd", "Tightest 25%"])
by_market = low.groupby("market", observed=True)["full"].agg(["size", "mean"]).round(3)
print(by_market)
print(low.groupby("market", observed=True)["nearby_occ"].agg(["min", "max"]).round(3))

tight = low[low["nearby_occ"] >= 0.85]
many_open = tight["good_open_share"] >= tight["good_open_share"].quantile(0.75)
print("tight area, few open good beds:", round(tight[~many_open]["full"].mean(), 3))
print("tight area, many open good beds:", round(tight[many_open]["full"].mean(), 3))

# action groups (tight = nearby homes 85%+ full, at least 3 nearby)
low["tight"] = (low["nearby_occ"] >= 0.85) & (low["n_nearby"] >= 3)
low["action"] = "In between"
low.loc[(low["occupancy"] >= 0.85) & low["tight"], "action"] = "Buy and fix"
low.loc[(low["occupancy"] >= 0.85) & ~low["tight"], "action"] = "Pay less"
low.loc[(low["occupancy"] < 0.75) & low["tight"], "action"] = "Turnaround target"
low.loc[(low["occupancy"] < 0.75) & ~low["tight"], "action"] = "Pass"
groups = low.groupby("action").agg(homes=("full", "size"), occupancy=("occupancy", "mean"),
                                   nearby_occ=("nearby_occ", "mean")).round(3)
groups.to_csv("output/action_groups.csv")
print(groups)

# typical examples: closest to the middle of each group
low["dist"] = (low["occupancy"] - low.groupby("action")["occupancy"].transform("median")).abs() + \
    (low["nearby_occ"] - low.groupby("action")["nearby_occ"].transform("median")).abs()
ex = low[(low["n_nearby"] >= 3) & (low["overall"] <= 2)].sort_values("dist").groupby("action").head(2)
ex = ex[["action", "name", "city", "state", "beds", "occupancy", "overall", "nearby_occ"]].sort_values("action")
ex.to_csv("output/action_examples.csv", index=False)
print(ex)

# homes the model got most wrong
test = low.loc[X_test.index].copy()
test["p_full"] = rf.predict_proba(X_test)[:, 1]
miss = pd.concat([test[test["full"] == 1].nsmallest(3, "p_full"), test[test["full"] == 0].nlargest(3, "p_full")])
print(miss[["name", "city", "state", "cluster", "occupancy", "n_nearby", "p_full"]].round(3))

# --- charts ---
fig, ax = plt.subplots(figsize=(9, 4.5))
vals = by_market["mean"] * 100
ax.bar(by_market.index.astype(str), vals, color=["#9aa3ad"] * 3 + ["#2a78d6"])
for i, v in enumerate(vals):
    ax.text(i, v + 1.5, f"{v:.0f}%", ha="center")
ax.set_ylabel("% of low-rated homes in the full cluster")
ax.set_xlabel("How full the other homes within 15 miles are")
ax.set_title("Low-rated homes stay full when their whole area is full")
ax.set_ylim(0, 90)
fig.tight_layout()
fig.savefig("figures/fig1_full_by_market.png", dpi=150)

fig, ax = plt.subplots(figsize=(9, 4))
ax.barh(results["model"], results["test_auc"], color=["#9aa3ad"] * 3 + ["#2a78d6"])
for i, v in enumerate(results["test_auc"]):
    ax.text(v + 0.01, i, f"{v:.2f}", va="center")
ax.axvline(0.5, color="gray", ls="--")
ax.set_xlim(0.4, 0.85)
ax.invert_yaxis()
ax.set_xlabel("Test AUC (0.5 = coin flip)")
ax.set_title("The CON law barely beats a coin flip")
fig.tight_layout()
fig.savefig("figures/fig2_models.png", dpi=150)

t = groups.loc[["Buy and fix", "Pay less", "Turnaround target", "Pass", "In between"]].reset_index()
t["occupancy"] = (t["occupancy"] * 100).round().astype(int).astype(str) + "%"
t["nearby_occ"] = (t["nearby_occ"] * 100).round().astype(int).astype(str) + "%"
t.columns = ["Group", "Homes", "Avg. occupancy", "Nearby homes' occupancy"]
fig, ax = plt.subplots(figsize=(8, 2.6))
ax.axis("off")
ax.table(cellText=t.values, colLabels=t.columns, loc="center", cellLoc="center").scale(1, 1.6)
ax.set_title("Low-rated homes sorted into action groups")
fig.tight_layout()
fig.savefig("figures/fig3_action_groups.png", dpi=150)
