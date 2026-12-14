# clean the data and run K-Means (same as my Module 3 post)
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

os.makedirs("output", exist_ok=True)

df = pd.read_csv("data/NH_ProviderInfo.csv", encoding="latin-1", low_memory=False)
df = df.rename(columns={
    "Provider Name": "name",
    "City/Town": "city",
    "State": "state",
    "Urban": "urban",
    "Ownership Type": "ownership",
    "Number of Certified Beds": "beds",
    "Average Number of Residents per Day": "residents",
    "Continuing Care Retirement Community": "ccrc",
    "Chain Name": "chain",
    "Overall Rating": "overall",
    "Health Inspection Rating": "health",
    "QM Rating": "qm",
    "Reported Total Nurse Staffing Hours per Resident per Day": "nurse_hours",
    "Reported RN Staffing Hours per Resident per Day": "rn_hours",
    "Total nursing staff turnover": "turnover",
    "Total Weighted Health Survey Score": "health_score",
    "Total Amount of Fines in Dollars": "fines",
})

# cleaning
df["occupancy"] = df["residents"] / df["beds"]
df = df.dropna(subset=["beds", "residents"])
df = df[df["beds"] >= 10]
df = df[df["occupancy"] <= 1.10]
df["occupancy"] = df["occupancy"].clip(upper=1.0)

df["log_beds"] = np.log(df["beds"])
df["log_residents"] = np.log(df["residents"].clip(lower=1))
df["log_health_score"] = np.log1p(df["health_score"])
df["log_fines"] = np.log1p(df["fines"])

features = ["occupancy", "log_beds", "log_residents", "nurse_hours", "rn_hours", "turnover",
            "overall", "health", "qm", "log_health_score", "log_fines"]
df = df.dropna(subset=features).reset_index(drop=True)
print("Homes:", len(df))

X = StandardScaler().fit_transform(df[features])
km = KMeans(n_clusters=4, n_init=20, random_state=42).fit(X)
df["cluster"] = km.labels_

# renumber so cluster 0 is the emptiest and 3 is the fullest
order = df.groupby("cluster")["occupancy"].mean().sort_values().index
df["cluster"] = df["cluster"].map({old: new for new, old in enumerate(order)})

print(df.groupby("cluster")[["occupancy", "beds", "overall"]].mean().round(2))
df.to_csv("output/facilities_with_clusters.csv", index=False)
