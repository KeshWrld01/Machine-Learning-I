import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from google.colab import files

uploaded = files.upload()

matches = pd.read_csv("matches.csv")
deliveries = pd.read_csv("deliveries.csv")

print("Matches shape:", matches.shape)
print("Matches null values:\n", matches.isnull().sum())

plt.figure(figsize=(10, 6))
sns.heatmap(matches.isnull(), cmap="viridis")
plt.title("Matches Missing Values")
plt.show()

matches.drop(columns=["umpire3"], errors="ignore", inplace=True)
matches.dropna(inplace=True)

print("Matches shape after cleaning:", matches.shape)
print("Matches remaining nulls:\n", matches.isnull().sum())

print("\nDeliveries shape:", deliveries.shape)
print("Deliveries null values:\n", deliveries.isnull().sum())

plt.figure(figsize=(10, 6))
sns.heatmap(deliveries.isnull(), cmap="viridis")
plt.title("Deliveries Missing Values")
plt.show()

deliveries.drop(columns=["player_dismissed", "dismissal_kind", "fielder"], errors="ignore", inplace=True)
deliveries.dropna(inplace=True)

print("Deliveries shape after cleaning:", deliveries.shape)
print("Deliveries remaining nulls:\n", deliveries.isnull().sum())

merged_data = pd.merge(deliveries, matches, left_on="match_id", right_on="id", how="inner")
print("\nMerged dataset shape:", merged_data.shape)
print(merged_data.head())
