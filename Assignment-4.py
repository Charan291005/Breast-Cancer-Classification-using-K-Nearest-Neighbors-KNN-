import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset (Breast Cancer Wisconsin Diagnostic)
url = "https://raw.githubusercontent.com/kairess/breast_cancer_prediction/master/data.csv"
df = pd.read_csv(url)

# Task 1: Data Understanding
print("First five records:")
print(df.head())
print("
Dataset info:")
print(df.info())
print("
Summary statistics:")
print(df.describe())

# Remove unnecessary columns
if "id" in df.columns:
    df = df.drop(columns=["id"])
unnamed = [c for c in df.columns if c.startswith("Unnamed")]
if unnamed:
    df = df.drop(columns=unnamed)

# Numerical features and target
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"]

# Task 2: Preprocessing
print("
Missing values before dropping:")
print(df.isnull().sum())

# Drop rows with missing values to satisfy KNN requirements
df = df.dropna()
X = df.drop(columns=["diagnosis"])
y = df["diagnosis"]

# Encode target variable (M/B)
y_encoded = (y == "M").astype(int)

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)

# Task 3: Model Development (KNN, k=5)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

# Task 4: Model Evaluation
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("
Model Evaluation:")
print(f"Accuracy: {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall: {rec:.4f}")
print(f"F1-Score: {f1:.4f}")

# Confusion matrix plot
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Benign","Malignant"], yticklabels=["Benign","Malignant"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - KNN (k=5)")
plt.tight_layout()
plt.savefig("output/confusion_matrix_knn.png")
plt.close()

# Observations
print("
Observations:")
print("1. The KNN classifier with k=5 achieves high accuracy on the test set, indicating strong performance in distinguishing malignant from benign tumors.")
print("2. Feature scaling is essential for KNN because the algorithm relies on distance calculations; without scaling, features with larger numeric ranges would dominate the distance metric.")
