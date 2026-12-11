import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Crop Recommendation", page_icon="🌾", layout="centered")


# ---------------------------------------------------------------------------
# Data loading + cleaning (same IQR-clipping logic as the notebook)
# ---------------------------------------------------------------------------
@st.cache_data
def load_and_clean_data(file):
    df = pd.read_csv(file)

    def clip_outliers(series):
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lb, ub = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        return series.clip(lb, ub)

    for col in ["K", "P", "temperature", "humidity", "rainfall"]:
        df[col] = clip_outliers(df[col])

    return df


# ---------------------------------------------------------------------------
# Model training (cached so it only runs once per session)
# ---------------------------------------------------------------------------
@st.cache_resource
def train_model(df):
    X = df.drop("label", axis=1)
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train_scaled, y_train)

    acc = accuracy_score(y_test, model.predict(X_test_scaled))

    return model, scaler, acc, X.columns.tolist()


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("🌾 Crop Recommendation System")
st.write(
    "Enter your soil nutrients and local climate readings, and the model "
    "will recommend the most suitable crop to grow."
)

uploaded_file = st.file_uploader("Upload Crop_recommendation.csv", type=["csv"])

if uploaded_file is None:
    st.info("👆 Upload the `Crop_recommendation.csv` file to get started.")
    st.stop()

df = load_and_clean_data(uploaded_file)

model, scaler, accuracy, feature_cols = train_model(df)

with st.sidebar:
    st.header("Model info")
    st.metric("Test accuracy", f"{accuracy * 100:.2f}%")
    st.caption(f"Trained on {len(df):,} rows • RandomForestClassifier")

st.subheader("Input parameters")

col1, col2 = st.columns(2)

with col1:
    N = st.number_input("Nitrogen (N)", min_value=0.0, max_value=200.0, value=float(df["N"].median()))
    P = st.number_input("Phosphorus (P)", min_value=0.0, max_value=200.0, value=float(df["P"].median()))
    K = st.number_input("Potassium (K)", min_value=0.0, max_value=250.0, value=float(df["K"].median()))
    temperature = st.number_input(
        "Temperature (°C)", min_value=0.0, max_value=60.0, value=float(df["temperature"].median())
    )

with col2:
    humidity = st.number_input(
        "Humidity (%)", min_value=0.0, max_value=100.0, value=float(df["humidity"].median())
    )
    ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=float(df["ph"].median()))
    rainfall = st.number_input(
        "Rainfall (mm)", min_value=0.0, max_value=500.0, value=float(df["rainfall"].median())
    )

if st.button("🔍 Recommend Crop", type="primary", use_container_width=True):
    input_df = pd.DataFrame(
        [[N, P, K, temperature, humidity, ph, rainfall]], columns=feature_cols
    )
    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)[0]

    st.success(f"### Recommended crop: **{prediction.capitalize()}**")

    # Show top 5 most likely crops
    proba_df = pd.DataFrame(
        {"Crop": model.classes_, "Probability": probabilities}
    ).sort_values("Probability", ascending=False).head(5)
    proba_df["Probability"] = (proba_df["Probability"] * 100).round(2).astype(str) + "%"

    st.write("Top predictions:")
    st.dataframe(proba_df.set_index("Crop"), use_container_width=True)

st.divider()
with st.expander("📊 Explore the dataset"):
    st.dataframe(df.head(20), use_container_width=True)
    st.bar_chart(df["label"].value_counts())
