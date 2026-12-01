import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

data = {
    'X': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Y': [2.5, 4.1, 6.2, 7.8, 10.5, 11.9, 14.2, 16.0, 18.1, 20.3]
}
df = pd.DataFrame(data)
print("Dataset:")
print(df)

X = df[['X']].values
y = df['Y'].values

model = LinearRegression()
model.fit(X, y)

y_pred = model.predict(X)

mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

print(f"\nSlope (Coefficient): {model.coef_[0]:.4f}")
print(f"Intercept: {model.intercept_:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R-squared (R^2) Score: {r2:.4f}")

plt.figure(figsize=(8, 5))
plt.scatter(X, y, color='blue', label='Actual Data Points')
plt.plot(X, y_pred, color='red', linewidth=2, label='Regression Line')
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Regression Analysis with Plot")
plt.legend()
plt.grid(True)
plt.show()
