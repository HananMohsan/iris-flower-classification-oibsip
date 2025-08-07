import streamlit as st
import joblib
import numpy as np

# Load trained model and label encoder
model = joblib.load('iris_model.pkl')
le = joblib.load('label_encoder.pkl')

# UI Title
st.set_page_config(page_title="Iris Predictor @Hanan", layout="centered")
st.title("Iris Flower Species Predictor @Hanan")
st.markdown("Enter flower measurements to predict its species using a trained ML model.")


# User input sliders
sepal_length = st.slider("Sepal Length (cm)", 4.0, 8.0, 5.1)
sepal_width = st.slider("Sepal Width (cm)", 2.0, 4.5, 3.5)
petal_length = st.slider("Petal Length (cm)", 1.0, 7.0, 1.4)
petal_width = st.slider("Petal Width (cm)", 0.1, 2.5, 0.2)

# Prediction
if st.button("Predict"):
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(features)
    species = le.inverse_transform(prediction)[0]
    
    st.success(f" Predicted Species: **{species}**")
