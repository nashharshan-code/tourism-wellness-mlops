"""
Streamlit app for predicting whether a customer will purchase the
Wellness Tourism Package. Loads the registered best model from the
Hugging Face model hub.
"""

import joblib
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download

# TODO: replace with your own Hugging Face username/org
HF_USERNAME = "Nashharshan"
MODEL_REPO_ID = f"{HF_USERNAME}/tourism-wellness-model"


@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename="best_model.joblib",
        repo_type="model",
    )
    return joblib.load(model_path)


model = load_model()

st.title("Wellness Tourism Package - Purchase Prediction")
st.write(
    "Enter the customer's details below to predict whether they are "
    "likely to purchase the Wellness Tourism Package."
)

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    type_of_contact = st.selectbox(
        "Type of Contact", ["Self Enquiry", "Company Invited"]
    )
    city_tier = st.selectbox("City Tier", [1, 2, 3])
    duration_of_pitch = st.number_input(
        "Duration of Pitch (minutes)", min_value=0, max_value=180, value=15
    )
    occupation = st.selectbox(
        "Occupation", ["Salaried", "Free Lancer", "Small Business", "Large Business"]
    )
    gender = st.selectbox("Gender", ["Male", "Female"])
    number_of_person_visiting = st.number_input(
        "Number of Persons Visiting", min_value=1, max_value=10, value=2
    )
    number_of_followups = st.number_input(
        "Number of Follow-ups", min_value=0, max_value=10, value=3
    )
    product_pitched = st.selectbox(
        "Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"]
    )

with col2:
    preferred_property_star = st.selectbox("Preferred Property Star", [3.0, 4.0, 5.0])
    marital_status = st.selectbox(
        "Marital Status", ["Single", "Married", "Divorced"]
    )
    number_of_trips = st.number_input(
        "Number of Trips per Year", min_value=0, max_value=25, value=3
    )
    passport = st.selectbox("Holds Passport?", ["Yes", "No"])
    pitch_satisfaction_score = st.slider("Pitch Satisfaction Score", 1, 5, 3)
    own_car = st.selectbox("Owns a Car?", ["Yes", "No"])
    number_of_children_visiting = st.number_input(
        "Number of Children Visiting (below age 5)", min_value=0, max_value=5, value=0
    )
    designation = st.selectbox(
        "Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"]
    )
    monthly_income = st.number_input(
        "Monthly Income", min_value=0, max_value=200000, value=25000
    )

if st.button("Predict"):
    input_df = pd.DataFrame(
        [
            {
                "TypeofContact": type_of_contact,
                "Occupation": occupation,
                "Gender": gender,
                "ProductPitched": product_pitched,
                "MaritalStatus": marital_status,
                "Designation": designation,
                "Age": age,
                "CityTier": city_tier,
                "DurationOfPitch": duration_of_pitch,
                "NumberOfPersonVisiting": number_of_person_visiting,
                "NumberOfFollowups": number_of_followups,
                "PreferredPropertyStar": preferred_property_star,
                "NumberOfTrips": number_of_trips,
                "Passport": 1 if passport == "Yes" else 0,
                "PitchSatisfactionScore": pitch_satisfaction_score,
                "OwnCar": 1 if own_car == "Yes" else 0,
                "NumberOfChildrenVisiting": number_of_children_visiting,
                "MonthlyIncome": monthly_income,
            }
        ]
    )

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0, 1]

    if prediction == 1:
        st.success(f"Likely to purchase the package (probability: {probability:.1%})")
    else:
        st.info(f"Unlikely to purchase the package (probability: {probability:.1%})")
