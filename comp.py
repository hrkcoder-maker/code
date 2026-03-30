import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

# XGBoost
from xgboost import XGBClassifier

# Load dataset
data = pd.read_csv("stainless.csv")

# Encode categorical columns
le = LabelEncoder()
for col in data.columns:
    if data[col].dtype == 'object':
        data[col] = le.fit_transform(data[col])

# Split features and target
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Convert continuous target to categorical (IMPORTANT FIX)
y = pd.cut(y, bins=3, labels=[0, 1, 2])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(),
    "XGBoost": XGBClassifier(eval_metric='logloss'),
    "ANN (MLP)": MLPClassifier(max_iter=500)
}

results = {}

print("\n===== Accuracy Comparison =====\n")

# Train & evaluate
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name}: {acc:.4f}")

# Find best model
best_model = max(results, key=results.get)

print("\nBest Model:", best_model)
print("Best Accuracy:", results[best_model])

# ================= GRAPH =================
plt.style.use('seaborn-v0_8')

plt.figure(figsize=(10,5))

# Single professional color
bars = plt.bar(results.keys(), results.values(), color='#4C72B0')

# Highlight best model
for bar, name in zip(bars, results.keys()):
    if name == best_model:
        bar.set_color('#DD8452')

# Labels & title
plt.xlabel("Algorithms", fontsize=12)
plt.ylabel("Accuracy", fontsize=12)
plt.title("Classification Algorithm Comparison", fontsize=14)

plt.xticks(rotation=30)

# Add values on top
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2,
             yval,
             f"{yval:.2f}",
             ha='center',
             va='bottom',
             fontsize=9)

# Light grid
plt.grid(axis='y', linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()