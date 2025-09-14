import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("rockfall_simulated.csv")

# Split features & target
X = data.drop("label", axis=1)
y = data["label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# App title
st.title("⛰️ Rockfall Prediction and Alert System")

# Show accuracy
y_pred = model.predict(X_test)
st.write("### Model Accuracy:", round(accuracy_score(y_test, y_pred)*100, 2), "%")

# User input section
st.write("### Enter Mine Conditions to Predict Rockfall Risk")

slope_angle = st.slider("Slope Angle (degrees)", 0, 90, 30)
rock_size = st.slider("Rock Size (cm)", 0, 500, 50)
moisture = st.slider("Moisture (%)", 0, 100, 20)
vibration = st.slider("Vibration Level", 0, 10, 2)
crack_width = st.slider("Crack Width (mm)", 0, 50, 5)

# Prediction
if st.button("Predict Rockfall Risk"):
    user_data = [[slope_angle, rock_size, moisture, vibration, crack_width]]
    prediction = model.predict(user_data)[0]

    if prediction == 1:
        st.error("⚠️ Rockfall Risk Detected! Take Immediate Action!")
    else:
        st.success("✅ Safe: No Rockfall Risk")
