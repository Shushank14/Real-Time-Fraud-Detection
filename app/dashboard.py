import json
from pathlib import Path
from datetime import date, datetime, time

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT / "models" / "metadata.json"
API_URL = "https://fraud-detection-api-yrh1.onrender.com/predict"

REFERENCE_DATE = date(2013, 9, 1)

st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Real-Time Fraud Detection System")
st.caption("Machine Learning-Powered Credit Card Fraud Detection")

st.markdown("---")

if not METADATA_PATH.exists():
    st.error("Model metadata not found.")
    st.stop()

with open(METADATA_PATH, "r") as file:
    metadata = json.load(file)

medians = metadata["medians"]

st.subheader("Transaction Information")

st.info("Enter transaction date, time and amount. Advanced features are optional.")

transaction = {}

with st.form("transaction_form"):

    st.markdown("### 📅 Transaction Date")

    selected_date = st.date_input(
        "Select Date",
        value=date.today(),
        format="DD/MM/YYYY"
    )

    st.markdown("### 🕒 Transaction Time")

    col1, col2, col3 = st.columns(3)

    with col1:
        hour = st.selectbox("Hour", range(1, 13))

    with col2:
        minute = st.selectbox("Minute", range(60))

    with col3:
        period = st.selectbox("AM / PM", ["AM", "PM"])

    hour_24 = hour % 12

    if period == "PM":
        hour_24 += 12

    selected_time = time(hour_24, minute)

    selected_datetime = datetime.combine(
        selected_date,
        selected_time
    )

    reference_datetime = datetime.combine(
        REFERENCE_DATE,
        time(0, 0)
    )

    elapsed_seconds = (
        selected_datetime - reference_datetime
    ).total_seconds()

    transaction["Time"] = elapsed_seconds

    st.markdown("### 💳 Transaction Amount")

    transaction["Amount"] = st.number_input(
        "Enter Transaction Amount",
        min_value=0.0,
        value=float(medians["Amount"]),
        format="%.2f"
    )

    with st.expander("Advanced Features (Optional)"):

        st.caption(
            "V1–V28 are anonymized mathematical features. "
            "Leave unchanged unless you have actual feature values."
        )

        cols = st.columns(2)

        for index in range(1, 29):
            feature = f"V{index}"

            with cols[(index - 1) % 2]:
                transaction[feature] = st.number_input(
                    feature,
                    value=float(medians[feature]),
                    format="%.6f",
                    key=feature
                )

    submitted = st.form_submit_button(
        "🔍 Analyze Transaction",
        use_container_width=True
    )

if submitted:

    try:
        with st.spinner("Analyzing transaction..."):

            response = requests.post(
                API_URL,
                json={"features": transaction},
                timeout=30
            )

            response.raise_for_status()
            result = response.json()

        st.markdown("---")
        st.subheader("Prediction Results")

        if result["prediction"] == 1:
            st.error("⚠️ Potential Fraud Detected")
        else:
            st.success("✅ Likely Legitimate Transaction")

        col1, col2 = st.columns(2)

        col1.metric(
            "Fraud Probability",
            f"{result['fraud_probability'] * 100:.2f}%"
        )

        col2.metric("Prediction", result["result"])

        st.progress(result["fraud_probability"])

        st.caption(f"Model Used: {result['model']}")

        if not 0 <= elapsed_seconds <= 172792:
            st.warning(
                "The selected date is outside the original dataset's "
                "two-day time range. The model can produce a prediction, "
                "but its reliability for this date is not established."
            )

        st.warning(
            "Educational demonstration only. V1–V28 default values "
            "are placeholders, not actual transaction measurements."
        )

    except requests.exceptions.RequestException as error:
        st.error(f"API connection failed: {error}")

st.markdown("---")

st.caption(
    "Python | Pandas | NumPy | Scikit-learn | XGBoost | "
    "SMOTE | FastAPI | Streamlit"
)