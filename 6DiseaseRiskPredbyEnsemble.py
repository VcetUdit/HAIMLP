# Disease Risk Prediction using Ensemble Learning
import warnings
warnings.filterwarnings("ignore")

from sklearn.datasets import load_breast_cancer  # built-in dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd

# Step 1: Load dataset
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target

# Step 2: Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 4: Define models
rf  = RandomForestClassifier(random_state=42)
gb  = GradientBoostingClassifier(random_state=42)
ada = AdaBoostClassifier(random_state=42)

# Step 5: Combine models in soft voting ensemble
ensemble = VotingClassifier(
    estimators=[('RF', rf), ('GB', gb), ('ADA', ada)], voting='soft'
)
ensemble.fit(X_train, y_train)

# Step 6: Evaluate performance
y_pred = ensemble.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%\n")
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Step 7: Predict on new sample
new_patient = pd.DataFrame([X.mean()])  # example patient using mean feature values
pred = ensemble.predict(new_patient)
risk = ensemble.predict_proba(new_patient)[0][1]
print(f"\nPredicted Class: {pred[0]} (Disease Risk: {risk*100:.2f}%)")
