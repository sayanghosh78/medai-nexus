import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import pickle
import json

from streamlit_option_menu import option_menu
from streamlit_lottie import st_lottie

from utils.auth import (
    create_users_table,
    login_user,
    register_user
)

# =========================================================
# DATABASE INIT
# =========================================================

create_users_table()

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="MedAI Nexus",
    page_icon="🩺",
    layout="wide"
)

# =========================================================
# SESSION STATE
# =========================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""

if "patient_data" not in st.session_state:
    st.session_state.patient_data = {}

# =========================================================
# LOAD MODELS
# =========================================================

with open("models/diabetes_model.pkl", "rb") as file:
    diabetes_model = pickle.load(file)

with open("models/diabetes_scaler.pkl", "rb") as file:
    diabetes_scaler = pickle.load(file)

with open("models/hepatitis_model.pkl", "rb") as file:
    hepatitis_model = pickle.load(file)

with open("models/hepatitis_scaler.pkl", "rb") as file:
    hepatitis_scaler = pickle.load(file)


# =========================================================
# LOAD ANIMATION
# =========================================================

def load_lottie(filepath):

    with open(filepath, "r") as f:
        return json.load(f)

lottie_animation = load_lottie(
    "assets/animation.json"
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    if st.session_state.logged_in:
        st.markdown(f"""
        ### 👤 Welcome
        ## {st.session_state.username}
        """)

    menu = [
        "Home",
        "Patient Details",
        "Diabetes Prediction",
        "Hepatitis Prediction",
        "Analysis",
        "History",
        "About"
    ]

    if st.session_state.logged_in:
        menu.append("Logout")
    else:
        menu.append("Login/Register")

    selected = option_menu(
        menu_title="MedAI Nexus",
        options=menu,
        icons=[
            "house",
            "person",
            "activity",
            "heart-pulse",
            "bar-chart",
            "clock-history",
            "info-circle",
            "box-arrow-in-right"
        ],
        menu_icon="hospital",
        default_index=0
    )


# =========================================================
# HOME PAGE
# =========================================================

if selected == "Home":

    st.markdown("""
    <style>

    .hero-box {
        background: linear-gradient(
            135deg,
            #0f172a,
            #1e3a8a,
            #2563eb
        );
        padding: 40px;
        border-radius: 25px;
        color: white;
        text-align: center;
        box-shadow: 0px 10px 30px rgba(0,0,0,0.3);
        margin-bottom: 30px;
    }

    .feature-card {
        background: #111827;
        padding: 25px;
        border-radius: 20px;
        color: white;
        text-align: center;
        transition: 0.3s;
        border: 1px solid #374151;
    }

    .feature-card:hover {
        transform: scale(1.03);
        border: 1px solid #3b82f6;
    }

    .metric-card {
        background: linear-gradient(
            135deg,
            #1e293b,
            #0f172a
        );
        padding: 20px;
        border-radius: 20px;
        text-align: center;
        color: white;
    }

    </style>
    """, unsafe_allow_html=True)

    # HERO SECTION

    st.markdown("""
    <div class="hero-box">

    <h1>🩺 MedAI Nexus</h1>

    <h3>
    AI-Powered Multi Disease Prediction Platform
    </h3>

    <p>
    Predict diseases instantly using advanced
    Machine Learning & AI algorithms.
    </p>

    </div>
    """, unsafe_allow_html=True)

    # ANIMATION

    st_lottie(
        lottie_animation,
        height=350
    )

    st.write("")

    # STATS SECTION

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
        <h1>2+</h1>
        <p>Diseases Supported</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
        <h1>95%</h1>
        <p>Prediction Accuracy</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
        <h1>AI</h1>
        <p>Smart ML Models</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    # FEATURES SECTION

    st.subheader("🚀 Platform Features")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="feature-card">
        <h2>🧪</h2>
        <h4>Diabetes Prediction</h4>
        <p>
        Predict diabetes risk using
        advanced ML models.
        </p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="feature-card">
        <h2>🫀</h2>
        <h4>Hepatitis Prediction</h4>
        <p>
        Analyze liver health with
        AI-powered predictions.
        </p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="feature-card">
        <h2>📊</h2>
        <h4>Health Analytics</h4>
        <p>
        Visualize patient health
        insights interactively.
        </p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    # ABOUT QUICK SECTION

    st.info(
        "✨ Smart Healthcare Powered by Artificial Intelligence"
    )


# =========================================================
# PATIENT DETAILS
# =========================================================

elif selected == "Patient Details":

    st.title("👤 Patient Details")

    with st.form("patient_form"):

        patient_name = st.text_input(
            "Patient Name"
        )

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        weight = st.number_input(
            "Weight (kg)",
            min_value=1.0
        )

        height = st.number_input(
            "Height (cm)",
            min_value=1.0
        )

        blood_pressure = st.number_input(
            "Blood Pressure"
        )

        submitted = st.form_submit_button(
            "Save Patient Details"
        )

        if submitted:

            st.session_state.patient_data = {
                "name": patient_name,
                "age": age,
                "gender": gender,
                "weight": weight,
                "height": height,
                "blood_pressure": blood_pressure
            }

            st.success(
                "Patient details saved successfully!"
            )

# =========================================================
# DIABETES PREDICTION
# =========================================================

elif selected == "Diabetes Prediction":

    patient = st.session_state.patient_data

    if not patient:
        st.warning(
            "Please fill Patient Details first."
        )
        st.stop()

    st.title("🩺 Diabetes Prediction")

    st.write("### Current Patient")
    st.write(patient)

    pregnancies = st.number_input("Pregnancies")
    glucose = st.number_input("Glucose")
    blood_pressure = st.number_input("Blood Pressure")
    skin_thickness = st.number_input("Skin Thickness")
    insulin = st.number_input("Insulin")
    bmi = st.number_input("BMI")
    dpf = st.number_input("Diabetes Pedigree Function")
    age = st.number_input("Age")

    if not st.session_state.logged_in:

        st.warning(
            "Please login to use prediction."
        )

        st.stop()

    if st.button("Predict Diabetes"):

        input_data = np.array([
            [
                pregnancies,
                glucose,
                blood_pressure,
                skin_thickness,
                insulin,
                bmi,
                dpf,
                age
            ]
        ])

        scaled_data = diabetes_scaler.transform(
            input_data
        )

        prediction = diabetes_model.predict(
            scaled_data
        )

        probability = diabetes_model.predict_proba(
            scaled_data
        )[0][1]

        if prediction[0] == 1:
            result = "Diabetic"
            st.error(
                f"Prediction: {result}"
            )
        else:
            result = "Non-Diabetic"
            st.success(
                f"Prediction: {result}"
            )

        st.write(
            f"Confidence: {probability:.2f}"
        )

        # Save history
        conn = sqlite3.connect("users.db")
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO history(
                patient_name,
                disease,
                prediction,
                confidence
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                patient["name"],
                "Diabetes",
                result,
                float(probability)
            )
        )

        conn.commit()
        conn.close()

# =========================================================
# HEPATITIS PREDICTION
# =========================================================

elif selected == "Hepatitis Prediction":

    patient = st.session_state.patient_data

    if not patient:
        st.warning(
            "Please fill Patient Details first."
        )
        st.stop()

    st.title("🧬 Hepatitis Prediction")

    st.write("### Current Patient")
    st.write(patient)

    albumin = st.number_input("Albumin")
    bilirubin = st.number_input("Bilirubin")
    alk_phosphate = st.number_input("Alkaline Phosphate")
    sgot = st.number_input("SGOT")
    proteins = st.number_input("Proteins")

    if not st.session_state.logged_in:

        st.warning(
            "Please login to use prediction."
        )

        st.stop()

    if st.button("Predict Hepatitis"):

        input_data = np.array([
            [
                albumin,
                bilirubin,
                alk_phosphate,
                sgot,
                proteins
            ]
        ])

        scaled_data = hepatitis_scaler.transform(
            input_data
        )

        prediction = hepatitis_model.predict(
            scaled_data
        )

        probability = hepatitis_model.predict_proba(
            scaled_data
        )[0][1]

        if prediction[0] == 1:
            result = "Positive"
            st.error(
                f"Prediction: {result}"
            )
        else:
            result = "Negative"
            st.success(
                f"Prediction: {result}"
            )

        st.write(
            f"Confidence: {probability:.2f}"
        )

        # Save history
        conn = sqlite3.connect("users.db")
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO history(
                patient_name,
                disease,
                prediction,
                confidence
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                patient["name"],
                "Hepatitis",
                result,
                float(probability)
            )
        )

        conn.commit()
        conn.close()


# =========================================================
# ANALYSIS PAGE
# =========================================================

if selected == "Analysis":

    st.title("📊 Health Analysis Dashboard")

    st.subheader("Patient Health Insights")

    col1, col2 = st.columns(2)

    with col1:
        st.info("Diabetes Risk Analysis")

        glucose = st.slider(
            "Glucose Level",
            50,
            250,
            120
        )

        bmi = st.slider(
            "BMI",
            10,
            50,
            25
        )

        st.line_chart([
            glucose,
            bmi
        ])

    with col2:
        st.info("Liver Health Analysis")

        bilirubin = st.slider(
            "Bilirubin",
            0,
            10,
            2
        )

        enzymes = st.slider(
            "Enzyme Level",
            0,
            300,
            100
        )

        st.bar_chart([
            bilirubin,
            enzymes
        ])


# =========================================================
# HISTORY
# =========================================================

elif selected == "History":

    if not st.session_state.logged_in:

        st.warning(
            "Login required to access history."
        )

        st.stop()

    st.title("📁 Prediction History")

    conn = sqlite3.connect(
        "users.db"
    )

    query = """
    SELECT
        patient_name,
        disease,
        prediction,
        confidence,
        timestamp
    FROM history
    ORDER BY timestamp DESC
    """

    history_df = pd.read_sql_query(
        query,
        conn
    )

    history_df = history_df.loc[
        :,
        ~history_df.columns.duplicated()
    ]

    st.dataframe(
        history_df,
        use_container_width=True
    )

    conn.close()


# =========================================================
# ABOUT PAGE
# =========================================================

if selected == "About":

    st.title("ℹ️ About MedAI Nexus")

    st.write("""
    MedAI Nexus is an AI-powered healthcare
    platform developed to assist users in predicting
    diseases using Machine Learning models.

    Features:

    ✅ Diabetes Prediction
    ✅ Hepatitis Prediction
    ✅ Patient History
    ✅ Health Analysis Dashboard
    ✅ Secure Login System

    Technologies Used:

    - Python
    - Streamlit
    - Scikit-learn
    - Pandas
    - NumPy
    - SQLite
    """)

    st.success(
        "Made with ❤️ using AI & Machine Learning"
    )


# =========================================================
# LOGIN / REGISTER
# =========================================================

elif selected == "Login/Register":

    st.title("🔐 Login / Register")

    tab1, tab2 = st.tabs([
        "Login",
        "Register"
    ])

    with tab1:

        username = st.text_input(
            "Username"
        )

        password = st.text_input(
            "Password",
            type="password"
        )

        if st.button("Login"):

            if login_user(username, password):

                st.session_state.logged_in = True
                st.session_state.username = username
                st.success(
                    "Login successful!"
                )
                st.rerun()

            else:
                st.error(
                    "Invalid credentials"
                )

    with tab2:

        new_user = st.text_input(
            "New Username"
        )

        new_pass = st.text_input(
            "New Password",
            type="password"
        )

        if st.button("Register"):

            if register_user(
                new_user,
                new_pass
            ):

                st.success(
                    "Registration successful!"
                )

            else:
                st.error(
                    "Username already exists"
                )

# =========================================================
# LOGOUT
# =========================================================

if selected == "Logout":

    st.session_state.logged_in = False
    st.session_state.username = ""

    st.success("Logged out successfully")
    st.rerun()

