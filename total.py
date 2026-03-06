import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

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
# 2. Models
# ----------------------------------
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "XGBoost": XGBClassifier(eval_metric='logloss'),
    "ANN": MLPClassifier(max_iter=1000, random_state=42),
    "SVM": SVC()
}

results = []

print("--------------------------------------------------------------------------------")
print(f"{'Algorithm':<15} {'TrainAcc':<10} {'TestAcc':<10} {'Precision':<10} {'Recall':<10} {'Sensitivity':<12} {'Specificity':<12}")
print("--------------------------------------------------------------------------------")

# ----------------------------------
# 3. Training and Evaluation
# ----------------------------------
for name, model in models.items():

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    TN, FP, FN, TP = cm.ravel()

    # Metrics
    train_acc = model.score(X_train, y_train)
    test_acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    sensitivity = recall
    specificity = TN / (TN + FP)

    print(f"{name:<15} {train_acc:<10.3f} {test_acc:<10.3f} {precision:<10.3f} {recall:<10.3f} {sensitivity:<12.3f} {specificity:<12.3f}")

    results.append([name, test_acc])

print("--------------------------------------------------------------------------------")

# ----------------------------------
# 4. Accuracy Comparison Graph
# ----------------------------------
results_df = pd.DataFrame(results, columns=["Algorithm", "Accuracy"])

plt.figure()
plt.plot(results_df["Algorithm"], results_df["Accuracy"])
plt.xticks(rotation=45)
plt.title("Accuracy Comparison of Algorithms")
plt.tight_layout()
plt.show()