import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from google.colab import files

uploaded = files.upload()
filename = list(uploaded.keys())[0]

df = pd.read_csv(filename)
print("Dataset preview:")
print(df.head())

x = df.iloc[:, 0].values
y = df.iloc[:, 1].values

n = len(x)
mean_x = np.mean(x)
mean_y = np.mean(y)

numerator = np.sum((x - mean_x) * (y - mean_y))
denominator = np.sum((x - mean_x) ** 2)

b1 = numerator / denominator
b0 = mean_y - (b1 * mean_x)

print(f"\nSlope (B1): {b1:.4f}")
print(f"Intercept (B0): {b0:.4f}")

y_pred = b0 + b1 * x

plt.figure(figsize=(8, 5))
plt.scatter(x, y, color='blue', label='Actual Data Points')
plt.plot(x, y_pred, color='red', linewidth=2, label='Regression Line')
plt.xlabel(df.columns[0])
plt.ylabel(df.columns[1])
plt.title("Simple Linear Regression Analysis")
plt.legend()
plt.grid(True)
plt.show()
