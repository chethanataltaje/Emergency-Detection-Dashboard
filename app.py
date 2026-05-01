import streamlit as st
import pandas as pd
import os
from streamlit_autorefresh import st_autorefresh
import matplotlib.pyplot as plt

st.set_page_config(page_title="Emergency Detection", layout="wide")

# Auto refresh
st_autorefresh(interval=3000, key="refresh")

st.title("🚨 Real-Time Emergency Detection Dashboard")

file_path = "D:/Emergency Detection/output.csv"

def load_data():
    if os.path.exists(file_path):
        return pd.read_csv(file_path, names=["label", "confidence", "text"])
    return pd.DataFrame(columns=["label", "confidence", "text"])

df = load_data()

# 🔹 Sidebar filter
st.sidebar.header("⚙ Controls")
if not df.empty:
    filter_label = st.sidebar.selectbox(
        "Filter by Type",
        ["All"] + list(df["label"].unique())
    )
else:
    filter_label = "All"

# Top metrics (by category)
colA, colB, colC = st.columns(3)

if not df.empty:
    counts = df["label"].value_counts()
    colA.metric("🔥 Fire", counts.get("Fire Emergency", 0))
    colB.metric("🚗 Traffic", counts.get("Traffic Accident", 0))
    colC.metric("🩺 Medical", counts.get("Medical Emergency", 0))
else:
    colA.metric("🔥 Fire", 0)
    colB.metric("🚗 Traffic", 0)
    colC.metric("🩺 Medical", 0)

st.divider()

# 🔹 Apply filter
if filter_label != "All":
    df = df[df["label"] == filter_label]

col1, col2 = st.columns(2)

# Live Feed
with col1:
    st.subheader("📡 Live Incident Feed")

    if not df.empty:
        for _, row in df.tail(10).iterrows():
            if row["label"] == "Fire Emergency":
                st.error(f"🔥 {row['text']}")
            elif row["label"] == "Traffic Accident":
                st.warning(f"🚗 {row['text']}")
            elif row["label"] == "Medical Emergency":
                st.info(f"🩺 {row['text']}")
            elif row["label"] == "Crime":
                st.error(f"🚔 {row['text']}")
            else:
                st.success(f"✅ {row['text']}")
    else:
        st.info("Waiting for data...")

# Charts
with col2:
    st.subheader("📊 Incident Distribution")

    if not df.empty:
        # ✅ Correct distribution (counts)
        st.bar_chart(df["label"].value_counts())

        # ✅ Confidence trend
        st.subheader("📈 Confidence Trend")
        fig, ax = plt.subplots()
        ax.plot(df["confidence"].tail(20))
        ax.set_ylim(0.9, 1.0)
        st.pyplot(fig)

st.divider()

# Table
st.subheader("📋 Recent Data")

if not df.empty:
    st.dataframe(df.tail(50), use_container_width=True)
else:
    st.warning("No data available")