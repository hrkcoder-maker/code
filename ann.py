import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

# Load Data
data = pd.read_csv("stainless.csv")
data.columns = data.columns.str.strip()

le = LabelEncoder()
data["material"] = le.fit_transform(data["material"])

data["Target"] = np.where(data["Temperature_C"] > 75, 1, 0)

X = data.drop(["Temperature_C", "Target"], axis=1)
y = data["Target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model

model = MLPClassifier(max_iter=1000, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
TN, FP, FN, TP = cm.ravel()

print("Artificial Neural Network (ANN)")
print("Confusion Matrix:\n", cm)
print("Training Accuracy:", model.score(X_train, y_train))
print("Testing Accuracy :", accuracy_score(y_test, y_pred))
print("Precision        :", precision_score(y_test, y_pred))
print("Recall           :", recall_score(y_test, y_pred))
print("Sensitivity      :", recall_score(y_test, y_pred))
print("Specificity      :", TN/(TN+FP))