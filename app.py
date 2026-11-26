"""Streamlit interface for the house-price prediction model."""

from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "house_price_model.pkl"

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")
st.title("🏠 House Price Prediction")
st.write(
    "Estimate a property's price using a machine-learning model. "
    "The result is an estimate, not a formal property valuation."
)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

model = load_model()

if model is None:
    st.warning("Model file not found. First run `python train.py` to train and save the model.")
    st.stop()

with st.form("property_form"):
    st.subheader("Enter property details")
    col1, col2 = st.columns(2)

    with col1:
        city = st.selectbox("City", ["Hyderabad", "Bengaluru", "Pune", "Chennai", "Mumbai", "Delhi"])
        area_sqft = st.number_input("Area (sq. ft.)", min_value=250, max_value=10000, value=1200, step=50)
        bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=2)
        bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
        property_type = st.selectbox("Property type", ["Apartment", "Independent House", "Villa"])
        age_years = st.number_input("Property age (years)", min_value=0, max_value=150, value=5)

    with col2:
        floor = st.number_input("Floor", min_value=0, max_value=100, value=3)
        total_floors = st.number_input("Total floors", min_value=1, max_value=100, value=10)
        parking_spaces = st.selectbox("Parking spaces", [0, 1, 2, 3, 4])
        furnishing_status = st.selectbox(
            "Furnishing status", ["Unfurnished", "Semi-furnished", "Furnished"]
        )
        distance = st.number_input(
            "Distance to city center (km)", min_value=0.0, max_value=100.0, value=5.0, step=0.5
        )
        amenities_count = st.number_input("Number of amenities", min_value=0, max_value=50, value=5)

    near_metro = st.selectbox("Near metro?", ["Yes", "No"])
    submitted = st.form_submit_button("Predict house price", type="primary")

if submitted:
    if floor > total_floors:
        st.error("Floor cannot be greater than total floors.")
    else:
        input_data = pd.DataFrame([{
            "city": city,
            "area_sqft": area_sqft,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "property_type": property_type,
            "age_years": age_years,
            "floor": floor,
            "total_floors": total_floors,
            "parking_spaces": parking_spaces,
            "furnishing_status": furnishing_status,
            "distance_to_city_center_km": distance,
            "amenities_count": amenities_count,
            "near_metro": near_metro
        }])
        prediction = float(model.predict(input_data)[0])
        st.success(f"Estimated property price: ₹{prediction:,.2f} lakh")
        st.caption("This estimate depends on the training dataset and should not replace a professional valuation.")
