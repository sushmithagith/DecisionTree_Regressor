import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ------------------------------------------------
# Page Configuration
# ------------------------------------------------
st.set_page_config(
    page_title="California House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# ------------------------------------------------
# Load CSS
# ------------------------------------------------
with open("static/styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ------------------------------------------------
# Load Model & Scaler
# ------------------------------------------------
model = pickle.load(open("models/DecisionTree_Regressor.pkl", "rb"))

scaler = pickle.load(open("models/scaler.pkl", "rb"))

# ------------------------------------------------
# Title
# ------------------------------------------------
st.markdown(
    "<h1 class='main-title'>🏠 California Housing Price Prediction</h1>",
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class='info-box'>
    Predict California house prices using Decision Tree Regression with GridSearchCV 🚀
    </div>
    """,
    unsafe_allow_html=True
)

# ------------------------------------------------
# Sidebar
# ------------------------------------------------
st.sidebar.header("⚙️ Model Information")

st.sidebar.success("Algorithm : Decision Tree Regressor")

st.sidebar.success("Hyperparameter Tuning : GridSearchCV")

st.sidebar.success("Dataset : California Housing")

# ------------------------------------------------
# User Inputs
# ------------------------------------------------

st.subheader("🧾 Enter House Details")

col1, col2 = st.columns(2)

with col1:

    median_income = st.number_input(
        "Median Income",
        min_value=0.0,
        value=3.5
    )

    house_age = st.number_input(
        "House Age",
        min_value=1,
        value=20
    )

    avg_rooms = st.number_input(
        "Average Rooms",
        min_value=1.0,
        value=5.0
    )

    avg_bedrooms = st.number_input(
        "Average Bedrooms",
        min_value=1.0,
        value=1.0
    )

with col2:

    population = st.number_input(
        "Population",
        min_value=1,
        value=1000
    )

    avg_occupancy = st.number_input(
        "Average Occupancy",
        min_value=1.0,
        value=3.0
    )

    latitude = st.number_input(
        "Latitude",
        value=34.0
    )

    longitude = st.number_input(
        "Longitude",
        value=-118.0
    )

# ------------------------------------------------
# Prediction
# ------------------------------------------------

if st.button("🎯 Predict House Price"):

    input_data = np.array([
        [
            median_income,
            house_age,
            avg_rooms,
            avg_bedrooms,
            population,
            avg_occupancy,
            latitude,
            longitude
        ]
    ])

    # Scaling

    scaled_data = scaler.transform(input_data)

    # Prediction

    prediction = model.predict(scaled_data)

    predicted_price = prediction[0] * 100000

    # Display Result

    st.markdown(
        f"""
        <div class='prediction-box'>
            🏡 Predicted House Price
            <br><br>
            <span>${predicted_price:,.2f}</span>
        </div>
        """,
        unsafe_allow_html=True
    )

# ------------------------------------------------
# Feature Information
# ------------------------------------------------

st.markdown("---")

st.subheader("📖 Feature Meanings")

with st.expander("Median Income"):
    st.write("Median income of households in the area.")

with st.expander("House Age"):
    st.write("Median age of houses in the block.")

with st.expander("Average Rooms"):
    st.write("Average number of rooms per household.")

with st.expander("Average Bedrooms"):
    st.write("Average number of bedrooms per household.")

with st.expander("Population"):
    st.write("Population living in the block.")

with st.expander("Average Occupancy"):
    st.write("Average number of people living in a household.")

with st.expander("Latitude"):
    st.write("Latitude location of the house.")

with st.expander("Longitude"):
    st.write("Longitude location of the house.")

# ------------------------------------------------
# Footer
# ------------------------------------------------

st.markdown(
    """
    <hr>
    <center>
    <h4>✨ Built using Streamlit, Scikit-Learn & GridSearchCV ✨</h4>
    </center>
    """,
    unsafe_allow_html=True
)