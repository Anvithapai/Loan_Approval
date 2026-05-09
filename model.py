import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle

# Load dataset
data = pd.read_csv("dataset.csv")


# Data Preprocessing

# Handle missing values
data = data.ffill().bfill()

# Fix Dependents column
data['Dependents'] = data['Dependents'].replace('3+', 3)

# Convert Loan_Status if needed
if data['Loan_Status'].dtype == 'object':
    data['Loan_Status'] = data['Loan_Status'].map({'Y': 1, 'N': 0})

# Encode categorical columns
le = LabelEncoder()
categorical_cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area']

for col in categorical_cols:
    data[col] = le.fit_transform(data[col])

# Drop Loan_ID
data = data.drop('Loan_ID', axis=1)


# Split Data

X = data.drop('Loan_Status', axis=1)
y = data['Loan_Status']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)


# Model Training

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


# Evaluation (IMPORTANT)

y_pred = model.predict(X_test)

print("\n Model Evaluation")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save model

pickle.dump(model, open('loan_model.pkl', 'wb'))
pickle.dump(scaler, open('scaler.pkl', 'wb'))

print("\n Model Trained and Saved Successfully!")