# download the CMS nursing home file
import os
import requests
import pandas as pd

url = "https://data.cms.gov/provider-data/api/1/metastore/schemas/dataset/items/4pq5-n9py"
info = requests.get(url).json()
csv_url = info["distribution"][0]["downloadURL"]
print("Downloading", csv_url)

os.makedirs("data", exist_ok=True)
r = requests.get(csv_url)
with open("data/NH_ProviderInfo.csv", "wb") as f:
    f.write(r.content)

df = pd.read_csv("data/NH_ProviderInfo.csv", encoding="latin-1", low_memory=False)
print(df.shape)
