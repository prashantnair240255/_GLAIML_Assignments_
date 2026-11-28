
# Section 1 : Title & Loading the Model
import os
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Wellness Tourism Package Prediction", page_icon="✈️")
st.title("Visit with Us — Wellness Tourism Package Prediction")
st.write("Enter customer details below to predict whether they will purchase the Wellness Tourism Package.")

# Load trained model once and cache it
MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_model.pkl")

@st.cache_resource
def load_model(path):
    return joblib.load(path)

model = load_model(MODEL_PATH)

#Section 2 : Input Form
col1, col2 = st.columns(2)

with col1:
    st.subheader("Customer Details")
    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    typeof_contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
    city_tier = st.selectbox("City Tier", [1, 2, 3])
    occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    marital_status = st.selectbox("Marital Status", ["Married", "Unmarried", "Divorced"])
    designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    monthly_income = st.number_input("Monthly Income", min_value=1000.0, max_value=200000.0, value=22000.0, step=500.0)
    passport = st.selectbox("Has Valid Passport?", ["Yes", "No"])
    own_car = st.selectbox("Owns a Car?", ["Yes", "No"])

with col2:
    st.subheader("Trip & Sales Interaction")
    num_person_visiting = st.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=3)
    num_children_visiting = st.number_input("Number of Children Visiting (< 5 yrs)", min_value=0, max_value=5, value=1)
    preferred_property_star = st.selectbox("Preferred Hotel Star Rating", [3.0, 4.0, 5.0])
    num_trips = st.number_input("Average Annual Trips", min_value=1, max_value=30, value=3)
    product_pitched = st.selectbox("Product Pitched", ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])
    duration_of_pitch = st.number_input("Duration of Pitch (mins)", min_value=1, max_value=130, value=15)
    num_followups = st.number_input("Number of Follow-ups", min_value=1, max_value=10, value=4)
    pitch_satisfaction_score = st.slider("Pitch Satisfaction Score", min_value=1, max_value=5, value=3)


# Section 3 : Build the Input DataFrame & Predict Button
# Assemble inputs into a single-row DataFrame matching X_train columns
input_data = pd.DataFrame([{
    "Age": float(age),
    "TypeofContact": typeof_contact,
    "CityTier": int(city_tier),
    "DurationOfPitch": float(duration_of_pitch),
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": int(num_person_visiting),
    "NumberOfFollowups": float(num_followups),
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": float(preferred_property_star),
    "MaritalStatus": marital_status,
    "NumberOfTrips": float(num_trips),
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": int(pitch_satisfaction_score),
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": float(num_children_visiting),
    "Designation": designation,
    "MonthlyIncome": float(monthly_income),
}])

# Predict when user clicks the button
if st.button("Predict Purchase Likelihood"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.success(f"Likely to Purchase the Wellness Tourism Package! (Probability: {probability:.2%})")
    else:
        st.warning(f"Not Likely to Purchase the Wellness Tourism Package. (Probability: {probability:.2%})")
