import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load Dataset
df = pd.read_csv("../data/cleaned_gate_cutoff.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# Encode Paper Code
encoder = LabelEncoder()
df["Paper_Code_Encoded"] = encoder.fit_transform(df["Paper Code"])

# Features
X = df[["Paper_Code_Encoded", "Year"]]

# Target
y = df["GEN"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Performance")
print("-----------------")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 2))

# Actual vs Predicted Plot
plt.figure(figsize=(8, 5))
plt.scatter(y_test, predictions)

plt.xlabel("Actual GEN Cutoff")
plt.ylabel("Predicted GEN Cutoff")
plt.title("Actual vs Predicted GATE Cutoff")

plt.savefig("../images/actual_vs_predicted.png")
plt.show()

# Feature Importance
importance = model.feature_importances_

plt.figure(figsize=(6, 4))
plt.bar(
    ["Paper Code", "Year"],
    importance
)

plt.title("Feature Importance")
plt.ylabel("Importance")

plt.savefig("../images/feature_importance.png")
plt.show()

print("\nImages saved successfully!")