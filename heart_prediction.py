# Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load Dataset
try:
    data = pd.read_csv("heart.csv")
    print("Dataset Loaded Successfully!\n")
except Exception as e:
    print("Error loading dataset:", e)
    exit()

# Display First 5 Rows
print("First 5 Records:")
print(data.head())

# Separate Features and Target
X = data.drop("target", axis=1)
y = data["target"]

# Split Dataset into Training and Testing Sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Logistic Regression Model
model = LogisticRegression(max_iter=1000)

# Train Model
model.fit(X_train, y_train)

# Make Predictions
y_pred = model.predict(X_test)

# Evaluate Model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# User Input for Prediction
print("\nEnter Patient Details:")

input_data = []

for column in X.columns:
    value = float(input(f"{column}: "))
    input_data.append(value)

# Convert Input to DataFrame
input_df = pd.DataFrame([input_data], columns=X.columns)

# Predict
prediction = model.predict(input_df)

print("\nPrediction Result:")
if prediction[0] == 1:
    print("⚠ Heart Disease Detected")
else:
    print("✔ No Heart Disease Detected")