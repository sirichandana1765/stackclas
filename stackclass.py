import streamlit as st
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Stack Classification", layout="centered")

st.title("🔷 Stack Classification (No .pkl Version)")

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data.csv")

target = df.columns[-1]
X = df.drop(columns=[target])
y = df[target]

# =========================
# TRAIN MODEL (EVERY RUN)
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

estimators = [
    ('rf', RandomForestClassifier()),
    ('dt', DecisionTreeClassifier())
]

model = StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression()
)

model.fit(X_train, y_train)

# =========================
# USER INPUT
# =========================
st.subheader("Enter Feature Values")

input_data = []

for i in range(X.shape[1]):
    val = st.number_input(f"Feature {i+1}", value=0.0)
    input_data.append(val)

input_array = np.array(input_data).reshape(1, -1)

# scale input
input_scaled = scaler.transform(input_array)

# =========================
# PREDICTION
# =========================
if st.button("Predict"):
    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)

    st.success(f"Prediction: {prediction[0]}")
    st.write("Probability:")
    st.write(probability)
