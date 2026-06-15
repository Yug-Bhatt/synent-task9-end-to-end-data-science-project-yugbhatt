import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Credit Card Fraud Detection Dashboard",
    layout="wide"
)

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("model/fraud_model.pkl")

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:

    st.header("Project Information")

    st.markdown("""
    **Project:** Credit Card Fraud Detection

    **Algorithm:** Random Forest Classifier

    **Tech Stack:**
    - Python
    - Scikit-Learn
    - Streamlit
    - Pandas

    **Developer:** Yug Bhatt
    """)

# -----------------------------
# Main Page
# -----------------------------
st.title("Credit Card Fraud Detection Dashboard")

st.write(
    "Upload transaction data and detect fraudulent transactions using a trained Machine Learning model."
)

st.divider()

# -----------------------------
# File Upload
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload Transaction Dataset",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    st.write("Shape:", df.shape)

    try:

        # -----------------------------
        # Large Dataset Optimization
        # -----------------------------
        if len(df) > 50000:

            st.warning(
                "Large dataset detected. Using first 10,000 rows for faster prediction."
            )

            df = df.head(10000)

        # -----------------------------
        # Create Prediction Copy
        # -----------------------------
        prediction_df = df.copy()

        # Remove target column if present
        if 'Class' in prediction_df.columns:
            prediction_df.drop(
                'Class',
                axis=1,
                inplace=True
            )

        # -----------------------------
        # Feature Engineering
        # -----------------------------
        scaler = StandardScaler()

        prediction_df['scaled_amount'] = scaler.fit_transform(
            prediction_df[['Amount']]
        )

        prediction_df['scaled_time'] = scaler.fit_transform(
            prediction_df[['Time']]
        )

        prediction_df.drop(
            ['Amount', 'Time'],
            axis=1,
            inplace=True
        )

        # -----------------------------
        # Prediction
        # -----------------------------
        predictions = model.predict(
            prediction_df
        )

        df['Prediction'] = predictions

        # -----------------------------
        # Metrics
        # -----------------------------
        fraud_count = (predictions == 1).sum()

        legit_count = (predictions == 0).sum()

        total_count = len(predictions)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Transactions",
            total_count
        )

        col2.metric(
            "Legitimate Transactions",
            legit_count
        )

        col3.metric(
            "Fraudulent Transactions",
            fraud_count
        )

        # -----------------------------
        # Results Table
        # -----------------------------
        st.subheader("Prediction Results")

        st.dataframe(df.head(20))

        # -----------------------------
        # Download Results
        # -----------------------------
        csv = df.to_csv(
            index=False
        )

        st.download_button(
            label="Download Results CSV",
            data=csv,
            file_name="fraud_detection_results.csv",
            mime="text/csv"
        )

    except Exception as e:

        st.error(
            f"Prediction Error: {e}"
        )

# -----------------------------
# Footer
# -----------------------------
st.divider()

st.caption(
    "Developed by Yug Bhatt | Synent Technologies Summer Internship 2026"
)