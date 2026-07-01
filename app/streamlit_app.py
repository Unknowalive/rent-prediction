"""Streamlit web application for house rent prediction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from rent_prediction.config import ConfigLoader
from rent_prediction.models.predictor import RentPredictor

CITY_OPTIONS = [
    "Mumbai",
    "Chennai",
    "Bangalore",
    "Hyderabad",
    "Delhi",
    "Kolkata",
]
AREA_TYPE_OPTIONS = {
    "Super Area": 1,
    "Carpet Area": 2,
    "Built Area": 3,
}
FURNISHING_OPTIONS = {
    "Unfurnished": 0,
    "Semi-Furnished": 1,
    "Furnished": 2,
}
TENANT_OPTIONS = {
    "Bachelors/Family": 2,
    "Bachelors": 1,
    "Family": 3,
}


@st.cache_resource
def load_predictor() -> RentPredictor:
    config = ConfigLoader(PROJECT_ROOT / "config" / "config.yaml").load()
    predictor = RentPredictor(config)
    predictor.load()
    return predictor


def load_metrics() -> dict:
    metrics_path = PROJECT_ROOT / "reports" / "model_metrics.json"
    if metrics_path.exists():
        with open(metrics_path, encoding="utf-8") as handle:
            return json.load(handle)
    return {}


def main() -> None:
    st.set_page_config(
        page_title="House Rent Prediction",
        page_icon="🏠",
        layout="wide",
    )

    st.title("🏠 House Rent Prediction")
    st.markdown(
        "Predict monthly rent for residential properties across major Indian cities "
        "using a production-grade machine learning pipeline."
    )

    metrics = load_metrics()
    if metrics:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Best Model", metrics.get("best_model", "N/A"))
        col2.metric("Test RMSE", f"₹{metrics.get('test_rmse', 0):,.0f}")
        col3.metric("Test MAE", f"₹{metrics.get('test_mae', 0):,.0f}")
        col4.metric("R² Score", f"{metrics.get('test_r2', 0):.3f}")

    st.divider()

    with st.form("prediction_form"):
        left, right = st.columns(2)

        with left:
            bhk = st.selectbox("BHK", options=[1, 2, 3, 4, 5, 6], index=1)
            size = st.number_input("Size (sq ft)", min_value=100, max_value=8000, value=1000)
            floor_level = st.number_input("Floor Level", min_value=0, max_value=30, value=2)
            bathrooms = st.selectbox("Bathrooms", options=[1, 2, 3, 4, 5], index=1)

        with right:
            city = st.selectbox("City", options=CITY_OPTIONS, index=3)
            area_type_label = st.selectbox(
                "Area Type",
                options=list(AREA_TYPE_OPTIONS.keys()),
                index=0,
            )
            furnishing_label = st.selectbox(
                "Furnishing Status",
                options=list(FURNISHING_OPTIONS.keys()),
                index=1,
            )
            tenant_label = st.selectbox(
                "Tenant Preferred",
                options=list(TENANT_OPTIONS.keys()),
                index=0,
            )

        submitted = st.form_submit_button("Predict Rent", type="primary")

    if submitted:
        try:
            predictor = load_predictor()
            payload = {
                "bhk": bhk,
                "size": size,
                "floor_level": floor_level,
                "area_type": area_type_label,
                "city": city,
                "furnishing_status": furnishing_label,
                "tenant_preferred": tenant_label,
                "bathroom": bathrooms,
            }
            prediction = predictor.clamp_prediction(predictor.predict(payload))
            st.success(f"### Predicted Monthly Rent: ₹{prediction:,.0f}")
        except Exception as exc:
            st.error(
                "Unable to generate prediction. Please train the model first "
                f"(`python scripts/train.py`). Details: {exc}"
            )

    with st.expander("Model Comparison"):
        comparison = metrics.get("comparison", [])
        if comparison:
            st.dataframe(comparison, use_container_width=True)
        else:
            st.info("Train the model to view comparison metrics.")

    comparison_plot = PROJECT_ROOT / "reports" / "model_comparison.png"
    importance_plot = PROJECT_ROOT / "reports" / "feature_importance.png"

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        if comparison_plot.exists():
            st.image(str(comparison_plot), caption="Model Comparison", use_container_width=True)
    with chart_col2:
        if importance_plot.exists():
            st.image(str(importance_plot), caption="Feature Importance", use_container_width=True)


if __name__ == "__main__":
    main()
