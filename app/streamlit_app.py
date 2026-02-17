from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st


st.set_page_config(page_title="Hotel Authenticity & Trust Dashboard", layout="wide")
st.title("AI-Based Hotel Authenticity and Customer Trust Analysis")
st.caption("MBA project demo dashboard for multimodal trust scoring.")

SAMPLE_PATH = Path("data/examples/sample_hotel_trust_scores.csv")
PROCESSED_PATH = Path("data/processed/hotel_trust_scores.csv")

uploaded = st.file_uploader("Upload hotel_trust_scores.csv", type=["csv"])
if uploaded is not None:
    df = pd.read_csv(uploaded)
elif PROCESSED_PATH.exists():
    st.info("Using generated processed output from data/processed/hotel_trust_scores.csv")
    df = pd.read_csv(PROCESSED_PATH)
elif SAMPLE_PATH.exists():
    st.warning("Processed output not found. Using bundled sample dataset for UI preview.")
    df = pd.read_csv(SAMPLE_PATH)
else:
    st.error("No dataset found. Upload hotel_trust_scores.csv to continue.")
    st.stop()

k1, k2, k3 = st.columns(3)
k1.metric("Hotels", int(df.shape[0]))
k2.metric("Avg Trust Score", round(float(df["trust_score"].mean()), 2))
k3.metric("Top Trust Score", round(float(df["trust_score"].max()), 2))

st.dataframe(df, use_container_width=True)

col1, col2 = st.columns(2)
with col1:
    st.subheader("Top Hotels by Trust Score")
    top = df.sort_values("trust_score", ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=top, x="trust_score", y="hotel_name", ax=ax, palette="viridis")
    ax.set_xlabel("Trust Score")
    ax.set_ylabel("Hotel")
    st.pyplot(fig)

with col2:
    st.subheader("Sentiment vs Image Similarity")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.scatterplot(
        data=df,
        x="sentiment_index",
        y="image_similarity_index",
        size="review_volume",
        hue="trust_score",
        palette="magma",
        ax=ax2,
    )
    st.pyplot(fig2)

st.subheader("Filtering")
min_score = st.slider("Minimum Trust Score", min_value=0.0, max_value=100.0, value=50.0)
st.dataframe(df[df["trust_score"] >= min_score], use_container_width=True)
