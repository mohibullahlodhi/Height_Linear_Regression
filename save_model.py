"""
Script to save the trained model and scaler from the notebook
Run this script to save the model files for Flask app
"""
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# Load data
df = pd.read_csv("height-weight.csv")

# Prepare data
X = df[['Weight']]
y = df['Height']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Scale data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
regression = LinearRegression(n_jobs=-1)
regression.fit(X_train_scaled, y_train)

# Save model and scaler
with open('flask_app/model.pkl', 'wb') as f:
    pickle.dump(regression, f)

with open('flask_app/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("✓ Model saved to flask_app/model.pkl")
print("✓ Scaler saved to flask_app/scaler.pkl")
print(f"✓ Model Coefficient: {regression.coef_[0]:.4f}")
print(f"✓ Model Intercept: {regression.intercept_:.2f}")
