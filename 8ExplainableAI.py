# EXP 8: Explainable AI in Healthcare (Light Version – Minimal Dependencies)

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 1: Load built-in dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

# Step 2: Split and scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Step 3: Train Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Step 4: Evaluate model
y_pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred), "\n")

# Step 5: Simple Explainability using Feature Importance
feature_importance = pd.Series(model.feature_importances_, index=data.feature_names)
sorted_features = feature_importance.sort_values(ascending=False)

print("Top 10 Important Features Influencing Prediction:\n")
print(sorted_features.head(10))

# Step 6: Predict for new patient sample
new_patient = X_test[0].reshape(1, -1)
prob = model.predict_proba(new_patient)[0][1]
pred = model.predict(new_patient)[0]
print(f"\nPrediction for new patient: {'Disease' if pred==1 else 'No Disease'}")
print(f"Predicted Disease Probability: {prob*100:.2f}%")