import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression

# ----------------------------------
# 1. Load Dataset
# ----------------------------------
data = pd.read_csv("stainless.csv")
data.columns = data.columns.str.strip()

# Encode categorical column
le = LabelEncoder()
data["material"] = le.fit_transform(data["material"])

# Create Binary Target (0 = Normal, 1 = Overheat)
threshold = 75
data["Target"] = np.where(data["Temperature_C"] > threshold, 1, 0)

# Features and Target
X = data.drop(["Temperature_C", "Target"], axis=1)
y = data["Target"]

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
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# ----------------------------------
# 3. Predict and Evaluate
# ----------------------------------
y_pred = model.predict(X_test)
y_pred_train = model.predict(X_train)

train_acc = model.score(X_train, y_train)
test_acc = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

# Confusion Matrix
cm = confusion_matrix(y_train, y_pred_train)
cm_test = confusion_matrix(y_test, y_pred)
TN, FP, FN, TP = cm.ravel()
sensitivity = recall
specificity = TN / (TN + FP)

print("--------------------------------------------------------------------------------")
print("Logistic Regression Results predicting Overheat Target:")
print(f"Train Accuracy: {train_acc:.3f}")
print(f"Test Accuracy: {test_acc:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall (Sensitivity): {recall:.3f}")
print(f"Specificity: {specificity:.3f}")
print("Confusion Matrix:\n", cm)
print("Confusion Matrix Test:\n", cm_test)
print("--------------------------------------------------------------------------------")
