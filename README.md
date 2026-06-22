# ProPhysio AI - Injury Prediction System

## Overview

ProPhysio AI is a machine learning-powered injury prediction system designed to assess an athlete's injury risk using sensor-based health and movement data.

The system uses:

* Acceleration (m/s²)
* Gyroscope (rad/s)
* Heart Rate (BPM)

to predict whether an athlete is:

* ✅ Safe
* ⚠️ At Risk
* 🚨 Injury Risk Detected

A user-friendly Gradio interface allows users to enter sensor values and receive real-time predictions.

---

## Features

* Injury risk prediction using Machine Learning
* Support Vector Machine (SVM) classifier
* Data preprocessing with StandardScaler
* Interactive Gradio web interface
* Easy deployment on Hugging Face Spaces, Render, or Railway

---

## Tech Stack

### Programming Language

* Python

### Libraries Used

* NumPy
* Pandas
* Scikit-learn
* Gradio

### Machine Learning

* Support Vector Machine (SVM)
* StandardScaler

---

## Project Structure

```text
ProPhysio-AI/
│
├── app.py
├── injury_data.csv
├── requirements.txt
├── README.md
```

---

## Dataset

The dataset contains the following features:

| Feature      | Description                  |
| ------------ | ---------------------------- |
| acceleration | Movement acceleration (m/s²) |
| gyroscope    | Angular velocity (rad/s)     |
| heart_rate   | Heart rate in BPM            |
| label        | Safe / At Risk / Injury      |

### Label Encoding

| Label   | Encoded Value |
| ------- | ------------- |
| Safe    | 0             |
| At Risk | 1             |
| Injury  | 2             |

---

## Installation

### Clone Repository

```bash
git clone https://github.com/your-username/ProPhysio-AI.git

cd ProPhysio-AI
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

Or

```bash
pip install numpy pandas scikit-learn gradio
```

---

## Running the Project

Run the application:

```bash
python app.py
```

You will see:

```text
Model Accuracy: XX%
Running on local URL: http://127.0.0.1:7860
```

Open the URL in your browser.

---

## Sample Inputs

### Safe

```text
Acceleration: 7.49
Gyroscope: 71.33
Heart Rate: 106
```

### At Risk

```text
Acceleration: 12.02
Gyroscope: 161.92
Heart Rate: 80
```

### Injury

```text
Acceleration: 3.63
Gyroscope: -163.72
Heart Rate: 129
```

---

## Model Workflow

1. Load dataset
2. Encode labels
3. Scale features using StandardScaler
4. Split data into training and testing sets
5. Train SVM classifier
6. Evaluate model accuracy
7. Predict injury risk through Gradio interface

---

## Author

**Sriram Pranay Kumar**

B.Tech - Artificial Intelligence & Machine Learning

CMR Technical Campus

GitHub: https://github.com/your-username

LinkedIn: https://linkedin.com/in/your-profile
