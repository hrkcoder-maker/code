import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.linear_model import LinearRegression

# ----------------------------------
# 1. Load Dataset
# ----------------------------------
data = pd.read_csv("stainless.csv")
data.columns = data.columns.str.strip()

# Encode categorical column
le = LabelEncoder()
data["material"] = le.fit_transform(data["material"])

# Features and Target (Predicting Temperature_C)
X = data.drop(["Temperature_C"], axis=1)
y = data["Temperature_C"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ----------------------------------
# 2. Model Training
# ----------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# ----------------------------------
# 3. Predict and Evaluate
# ----------------------------------
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("--------------------------------------------------------------------------------")
print("Linear Regression Results on predicting Temperature_C:")
print(f"Mean Absolute Error (MAE): {mae:.3f}")
print(f"Mean Squared Error (MSE): {mse:.3f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.3f}")
print(f"R-squared (R2): {r2:.3f}")
print("--------------------------------------------------------------------------------")

# ----------------------------------
# 4. Actual vs Predicted Plot
# ----------------------------------
plt.figure()
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual Temperature_C")
plt.ylabel("Predicted Temperature_C")
plt.title("Linear Regression: Actual vs Predicted")
plt.tight_layout()
plt.show()
