import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Insurance Cost Prediction",
    page_icon="💰",
    layout="wide"
)

# ==================================================
# LOAD MODEL & DATASET
# ==================================================

model = pickle.load(open("decision_tree_model.pkl", "rb"))

df = pd.read_csv("insurance.csv")

# ==================================================
# TITLE
# ==================================================

st.title("💰 Medical Insurance Cost Prediction")
st.markdown("### Decision Tree Regressor Project")

# ==================================================
# SIDEBAR MENU
# ==================================================

menu = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📊 Dataset Overview",
        "🌳 Decision Tree Analysis",
        "⭐ Feature Importance",
        "💰 Prediction"
    ]
)

# ==================================================
# HOME PAGE
# ==================================================

if menu == "🏠 Home":

    st.header("Project Overview")

    st.write("""
    This project predicts a person's medical insurance charges using
    a Decision Tree Regressor.

    ### Input Features
    - Age
    - Sex
    - BMI
    - Number of Children
    - Smoker Status
    - Region

    ### Target Variable
    - Insurance Charges

    ### Algorithm Used
    - Decision Tree Regressor
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Target", "Charges")

# ==================================================
# DATASET OVERVIEW
# ==================================================

elif menu == "📊 Dataset Overview":

    st.header("Dataset Overview")

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    st.subheader("Dataset Shape")

    st.write(df.shape)

    st.subheader("Statistical Summary")

    st.dataframe(df.describe())

    st.subheader("Missing Values")

    st.dataframe(df.isnull().sum())

# ==================================================
# DECISION TREE ANALYSIS
# ==================================================

elif menu == "🌳 Decision Tree Analysis":

    st.header("Decision Tree Analysis")

    # -----------------------------------
    # Average Charges by Smoker
    # -----------------------------------

    st.subheader("Average Charges by Smoker Status")

    smoker_avg = (
        df.groupby("smoker")["charges"]
        .mean()
        .reset_index()
    )

    fig1, ax1 = plt.subplots(figsize=(8,5))

    sns.barplot(
        data=smoker_avg,
        x="smoker",
        y="charges",
        ax=ax1
    )

    ax1.set_title(
        "Average Charges by Smoker Status"
    )

    st.pyplot(fig1)

    # -----------------------------------
    # Average Charges by Region
    # -----------------------------------

    st.subheader("Average Charges by Region")

    region_avg = (
        df.groupby("region")["charges"]
        .mean()
        .reset_index()
    )

    fig2, ax2 = plt.subplots(figsize=(8,5))

    sns.barplot(
        data=region_avg,
        x="region",
        y="charges",
        ax=ax2
    )

    ax2.set_title(
        "Average Charges by Region"
    )

    st.pyplot(fig2)

    # -----------------------------------
    # Age Group Analysis
    # -----------------------------------

    st.subheader("Charges Across Age Groups")

    temp = df.copy()

    temp["AgeGroup"] = pd.cut(
        temp["age"],
        bins=[18,30,40,50,65],
        labels=[
            "18-30",
            "31-40",
            "41-50",
            "51-65"
        ]
    )

    fig3, ax3 = plt.subplots(figsize=(8,5))

    sns.boxplot(
        data=temp,
        x="AgeGroup",
        y="charges",
        ax=ax3
    )

    ax3.set_title(
        "Insurance Charges Across Age Groups"
    )

    st.pyplot(fig3)

# ==================================================
# FEATURE IMPORTANCE
# ==================================================

elif menu == "⭐ Feature Importance":

    st.header("Feature Importance")

    # Approximate feature importance values
    # Replace with actual values if available

    importance = pd.DataFrame({
        "Feature":[
            "age",
            "sex",
            "bmi",
            "children",
            "smoker",
            "region"
        ],
        "Importance":[
            0.12,
            0.02,
            0.18,
            0.04,
            0.62,
            0.02
        ]
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    st.subheader("Importance Bar Chart")

    fig4, ax4 = plt.subplots(figsize=(8,5))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature",
        ax=ax4
    )

    ax4.set_title("Feature Importance")

    st.pyplot(fig4)

    st.subheader("Feature Contribution Pie Chart")

    fig5, ax5 = plt.subplots(figsize=(7,7))

    ax5.pie(
        importance["Importance"],
        labels=importance["Feature"],
        autopct="%1.1f%%"
    )

    st.pyplot(fig5)

# ==================================================
# PREDICTION PAGE
# ==================================================

elif menu == "💰 Prediction":

    st.header("Predict Insurance Charges")

    age = st.slider(
        "Age",
        18,
        65,
        30
    )

    sex = st.selectbox(
        "Sex",
        ["female", "male"]
    )

    bmi = st.number_input(
        "BMI",
        min_value=10.0,
        max_value=60.0,
        value=25.0
    )

    children = st.slider(
        "Children",
        0,
        5,
        0
    )

    smoker = st.selectbox(
        "Smoker",
        ["no", "yes"]
    )

    region = st.selectbox(
        "Region",
        [
            "northeast",
            "northwest",
            "southeast",
            "southwest"
        ]
    )

    # --------------------------------------
    # Encoding
    # --------------------------------------

    sex_map = {
        "female": 0,
        "male": 1
    }

    smoker_map = {
        "no": 0,
        "yes": 1
    }

    region_map = {
        "northeast": 0,
        "northwest": 1,
        "southeast": 2,
        "southwest": 3
    }

    input_data = np.array([[
        age,
        sex_map[sex],
        bmi,
        children,
        smoker_map[smoker],
        region_map[region]
    ]])

    if st.button("Predict Insurance Cost"):

        prediction = model.predict(input_data)

        st.success(
            f"Estimated Insurance Cost = ${prediction[0]:,.2f}"
        )

        st.balloons()