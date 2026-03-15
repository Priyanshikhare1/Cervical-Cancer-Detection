import streamlit as st
import numpy as np
import pickle

# ------------------------------
# Load Model
# ------------------------------

@st.cache_resource
def load_model():
    model = pickle.load(open("cervical_cancer_model.pkl", "rb"))
    return model

model = load_model()

# ------------------------------
# Page Config
# ------------------------------

st.set_page_config(
    page_title="Cervical Cancer Detection",
    page_icon="🩺",
    layout="wide"
)

# ------------------------------
# Sidebar
# ------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    ["Home", "Prediction", "About Model"]
)

# ------------------------------
# Home Page
# ------------------------------

if page == "Home":

    st.title("🩺 Cervical Cancer Risk Prediction")

    st.markdown("""
    This application predicts **cervical cancer risk** based on medical risk factors.

    The model was trained using machine learning to analyze patient health data.
    """)

    st.info("Navigate to the Prediction page to test the model.")

# ------------------------------
# Prediction Page
# ------------------------------

elif page == "Prediction":

    st.title("Patient Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 0, 100)
        partners = st.number_input("Number of sexual partners", 0, 20)
        first_intercourse = st.number_input("Age of first sexual intercourse", 0, 30)

    with col2:
        pregnancies = st.number_input("Number of pregnancies", 0, 15)
        smoking = st.selectbox("Smoking", [0,1])

    # Prepare input data
    input_data = np.array([[age, partners, first_intercourse, pregnancies, smoking]])

    if st.button("Predict Cancer Risk"):

        prediction = model.predict(input_data)
        probability = model.predict_proba(input_data)

        risk = probability[0][1] * 100

        st.metric("Cancer Risk Probability", f"{risk:.2f}%")

        if prediction[0] == 1:

            st.error("⚠ High Risk of Cervical Cancer")

            st.markdown("""
            ### Suggested Medical Action
            - Consult a gynecologist
            - Perform Pap smear test
            - Schedule medical screening
            """)

        else:
            st.success("Low Risk")

# ------------------------------
# About Model Page
# ------------------------------

elif page == "About Model":

    st.title("Model Information")

    st.markdown("""
    **Algorithm:** Random Forest

    **Dataset:** Cervical Cancer Risk Factors Dataset

    **Target Variable:** Biopsy

    **Purpose:** Detect cervical cancer risk based on patient medical history.
    """)

    st.write("Model built for educational and research purposes.")