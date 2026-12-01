import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from google.colab import files

uploaded = files.upload()
filename = list(uploaded.keys())[0]

df = pd.read_csv(filename)
print("Dataset Preview:")
print(df.head())

X = df.iloc[:, 0].values
Y = df.iloc[:, 1].values

m = 0.0
c = 0.0
learning_rate = 0.0001
epochs = 1000
n = float(len(X))

for i in range(epochs):
    Y_pred = m * X + c
    Dm = (-2 / n) * sum(X * (Y - Y_pred))
    Dc = (-2 / n) * sum(Y - Y_pred)
    m = m - learning_rate * Dm
    c = c - learning_rate * Dc

print(f"\nOptimized Slope (m): {m:.4f}")
print(f"Optimized Y-Intercept (c): {c:.4f}")

Y_pred = m * X + c

plt.figure(figsize=(8, 5))
plt.scatter(X, Y, color='blue', label='Actual Data Points')
plt.plot(X, Y_pred, color='red', linewidth=2, label='Gradient Descent Regression Line')
plt.xlabel(df.columns[0])
plt.ylabel(df.columns[1])
plt.title("Linear Regression Using Gradient Descent")
plt.legend()
plt.grid(True)
plt.show()
