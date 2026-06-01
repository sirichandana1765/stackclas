import streamlit as st
import numpy as np
import pickle

# Load model and scaler
model = pickle.load(open("models/model.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

st.set_page_config(page_title="Stack Classification App", layout="centered")

st.title("🔷 Stack Classification Prediction App")
st.write("Enter feature values below to get prediction")

# Input section
st.subheader("Input Features")

# Example: change number of features as per your dataset
feature_1 = st.number_input("Feature 1", value=0.0)
feature_2 = st.number_input("Feature 2", value=0.0)
feature_3 = st.number_input("Feature 3", value=0.0)
feature_4 = st.number_input("Feature 4", value=0.0)

features = np.array([[feature_1, feature_2, feature_3, feature_4]])

# Scale input
scaled_features = scaler.transform(features)

# Predict button
if st.button("Predict"):
    prediction = model.predict(scaled_features)
    probability = model.predict_proba(scaled_features)

    st.success(f"Prediction: {int(prediction[0])}")
    st.write("Probability:")
    st.write(probability)
