# Agriculture Crop Production Prediction
# Author: S.Pranthi

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset (replace with actual dataset file)
data = pd.read_csv("dataset.csv")

# Example preprocessing (adjust according to dataset columns)
data = data.dropna()
X = data.drop("Production", axis=1)   # Features
y = data["Production"]                # Target

# Convert categorical variables to numeric
X = pd.get_dummies(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))
