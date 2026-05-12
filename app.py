import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title("Store Sales Forecasting")

st.write("Sales Prediction Dashboard")

# CSV load
df = pd.read_csv("data/train.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head())

# Basic chart
st.subheader("Sales Chart")

if 'sales' in df.columns:
    fig, ax = plt.subplots()
    df['sales'].head(50).plot(ax=ax)
    st.pyplot(fig)

st.success("Project Running Successfully")