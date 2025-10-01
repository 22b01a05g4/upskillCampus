# Predictive Maintenance - Turbofan Engine RUL Prediction
# Author: S.Pranthi

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error

# Load dataset (replace with actual dataset file)
data = pd.read_csv("dataset.csv")

# Preprocessing (example: remove unit/time columns, keep sensor data)
X = data.drop(["RUL", "unit_number", "time_in_cycles"], axis=1)
y = data["RUL"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
