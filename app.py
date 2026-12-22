# print("Phase 1 ready!")

import os
import tempfile
import pandas as pd
import streamlit as st

from src.cv_classifier import predict_part_condition
from src.fte_calculator import calculate_fte_impact
from src.ml_predictor import MODEL_PATH, predict_repair_cost, train_cost_model
from src.rag_engine import answer_from_manual

st.set_page_config(page_title="AI Fleet & FTE Copilot", layout="wide")

st.title("AI Fleet Maintenance & FTE Copilot")
st.caption("End-to-End Portfolio App: Data Pipeline • ML Cost Predictor • CV Inspector • RAG • FDE FTE ROI")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Fleet Analytics",
    "2. Cost Predictor (ML)",
    "3. Visual Inspector (CV)",
    "4. Manual Copilot & FTE ROI",
])

with tab1:
    st.subheader("Maintenance Dataset Overview")
    data_path = "data/fleet_clean.csv"
    chart_path = "data/part_cost_chart.png"

    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Logs", len(df))
        c2.metric("Avg Repair Cost", f"PKR {df['repair_cost_pkr'].mean():,.0f}")
        c3.metric("Avg Cost / 1,000 km", f"PKR {df['cost_per_1000km_pkr'].mean():,.0f}")

        if os.path.exists(chart_path):
            st.image(chart_path, caption="Average Repair Cost by Part (PKR)")
        st.dataframe(df.head(20), use_container_width=True)
    else:
        st.warning("Run `python src/data_pipeline.py` first to generate fleet data.")

with tab2:
    st.subheader("Scikit-learn Repair Cost Predictor")
    col_a, col_b, col_c = st.columns(3)
    mileage = col_a.number_input("Mileage (km)", min_value=0, max_value=250000, value=48000, step=1000)
    days_oil = col_b.number_input("Days Since Oil Change", min_value=0, max_value=365, value=65, step=5)
    part = col_c.selectbox("Part Replaced", ["Brake Pads", "Chain Set", "Engine Oil", "Tire", "Battery"])

    if st.button("Predict Repair Cost"):
        if not os.path.exists(MODEL_PATH):
            train_cost_model()
        pred = predict_repair_cost(mileage, days_oil, part)
        st.success(f"Estimated Repair Cost: **PKR {pred:,.2f}**")
        if pred > 4000:
            st.warning("Escalation Rule Triggered: Cost exceeds 4,000 PKR — supervisor sign-off required.")

with tab3:
    st.subheader("Part Condition Inspector (Computer Vision)")
    uploaded_img = st.file_uploader("Upload part or inspection image", type=["png", "jpg", "jpeg"])

    if uploaded_img is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            tmp.write(uploaded_img.getbuffer())
            tmp_path = tmp.name

        try:
            result = predict_part_condition(tmp_path)
            st.image(uploaded_img, caption="Uploaded Image", width=320)
            st.info(
                f"Prediction: **{result['label']}** | "
                f"Confidence: **{result['confidence']}** | "
                f"Mode: `{result['mode']}`"
            )
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

with tab4:
    st.subheader("RAG Manual Copilot")
    question = st.text_input(
        "Ask a maintenance or escalation question",
        value="What is the oil change interval and escalation rule?",
    )
    if st.button("Ask Copilot"):
        rag_res = answer_from_manual(question)
        st.markdown(rag_res["answer"])
        st.caption(f"Mode: `{rag_res['mode']}`")

    st.divider()
    st.subheader("Forward Deployed Engineer (FDE) — FTE Impact Calculator")
    f1, f2, f3 = st.columns(3)
    bikes = f1.number_input("Fleet Size (Bikes)", min_value=1, max_value=2000, value=30)
    mins_per_bike = f2.number_input("Manual Mins / Bike / Week", min_value=1.0, max_value=300.0, value=25.0)
    hourly_rate = f3.number_input("Coordinator Cost (PKR / hr)", min_value=100.0, max_value=5000.0, value=600.0)

    fte = calculate_fte_impact(bikes, mins_per_bike, hourly_cost_pkr=hourly_rate)
    m1, m2, m3 = st.columns(3)
    m1.metric("Monthly Hours Saved", f"{fte['monthly_hours_saved']} hrs")
    m2.metric("FTE Saved", f"{fte['fte_saved']} FTE")
    m3.metric("Est. Monthly Savings", f"PKR {fte['monthly_cost_saved_pkr']:,.0f}")