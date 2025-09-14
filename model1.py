import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# Load dataset
data = pd.read_csv("rockfall_simulated.csv")

# STEP 1: Separate features and target
X = data.drop("label", axis=1)   # features (input)
y = data["label"]                # target (output)

# STEP 2: Split into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# STEP 3: Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# STEP 4: Predictions
y_pred = model.predict(X_test)

# STEP 5: Evaluation
print("\nModel Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

