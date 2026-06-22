import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import gradio as gr
import os

# Load dataset

df = pd.read_csv("injury_data.csv")

# Convert labels to numbers

label_mapping = {
"Safe": 0,
"At Risk": 1,
"Injury": 2
}

df["label"] = df["label"].map(label_mapping)

# Features and target

X = df[["acceleration", "gyroscope", "heart_rate"]]
y = df["label"]

# Scale features

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train/Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model

classifier = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42)
classifier.fit(X_train, y_train)

# Accuracy

y_pred = classifier.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")

# Prediction Function

def predict_injury(acceleration, gyroscope, heart_rate):
    input_data = np.array([[acceleration, gyroscope, heart_rate]])
    # Scale input and predict
    input_scaled = scaler.transform(input_data)
    prediction = int(classifier.predict(input_scaled)[0])

    # Debug logging to console so you can confirm what the model predicted
    print(f"DEBUG: input={input_data.tolist()}, scaled={input_scaled.tolist()}, pred={prediction}")

    # Return a clear label (include numeric class for debugging)
    if prediction == 0:
        return f"0 - ✅ Safe"
    elif prediction == 1:
        return f"1 - ⚠️ At Risk"
    else:
        return f"2 - 🚨 Injury Risk Detected"


# Gradio Interface

interface = gr.Interface(
fn=predict_injury,
inputs=[
gr.Number(label="Acceleration (m/s²)"),
gr.Number(label="Gyroscope (rad/s)"),
gr.Number(label="Heart Rate (BPM)")
],
outputs=gr.Textbox(label="Prediction"),
title="ProPhysio AI - Injury Prediction System",
description="Predict athlete injury risk using sensor data."
)

port = int(os.environ.get("PORT", 7860))

interface.launch(
    server_name="0.0.0.0",
    server_port=port
)
