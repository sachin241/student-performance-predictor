import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import joblib

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)

data = pd.read_csv("studentData.csv")

model = joblib.load("model.pkl")

st.title("Student Performance Predictor Dashboard")

st.markdown(
    """
    This application predicts student final scores using Machine Learning
    and provides interactive analytics dashboards.
    """
)

st.sidebar.header("Enter Student Details")

study_hours = st.sidebar.slider(
    "Study Hours",
    0,
    12,
    5
)

attendance = st.sidebar.slider(
    "Attendance (%)",
    0,
    100,
    80
)

sleep_hours = st.sidebar.slider(
    "Sleep Hours",
    0,
    12,
    7
)

previous_score = st.sidebar.slider(
    "Previous Score",
    0,
    100,
    75
)

input_data = np.array([
    [
        study_hours,
        attendance,
        sleep_hours,
        previous_score
    ]
])

prediction = model.predict(input_data)

st.subheader("Prediction Result")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Predicted Final Score",
        f"{prediction[0]:.2f}"
    )

with col2:
    st.metric(
        "Attendance",
        f"{attendance}%"
    )

with col3:
    st.metric(
        "Study Hours",
        f"{study_hours} hrs"
    )



fcol1, fcol2, fcol3 = st.columns(3)

with fcol1:
    attendance_filter = st.slider(
        "Minimum Attendance",
        0,
        100,
        60
    )

with fcol2:
    study_filter = st.slider(
        "Minimum Study Hours",
        0,
        12,
        2
    )

with fcol3:
    score_filter = st.slider(
        "Minimum Final Score",
        0,
        100,
        50
    )

filtered_data = data[
    (data["attendance"] >= attendance_filter) &
    (data["study_hours"] >= study_filter) &
    (data["final_score"] >= score_filter)
]

tab1, tab2, tab3 = st.tabs([
    "Basic Analytics",
    "Interactive Charts",
    "Advanced Insights"
])

with tab1:

    st.subheader("Study Hours vs Final Score")

    fig1 = px.scatter(
        filtered_data,
        x="study_hours",
        y="final_score",
        color="attendance",
        size="sleep_hours",
        hover_data=["previous_score"],
        title="Study Hours Impact on Final Score"
    )

    st.plotly_chart(fig1, use_container_width=True)

    st.subheader("Attendance vs Final Score")

    fig2 = px.line(
        filtered_data.sort_values("attendance"),
        x="attendance",
        y="final_score",
        markers=True,
        title="Attendance Impact on Final Score"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Final Score Distribution")

    fig3 = px.histogram(
        filtered_data,
        x="final_score",
        nbins=10,
        title="Distribution of Student Scores"
    )

    st.plotly_chart(fig3, use_container_width=True)

with tab2:

    st.subheader("Average Score by Study Hours")

    avg_scores = (
        filtered_data.groupby("study_hours")["final_score"]
        .mean()
        .reset_index()
    )

    fig4 = px.bar(
        avg_scores,
        x="study_hours",
        y="final_score",
        title="Average Final Score by Study Hours"
    )

    st.plotly_chart(fig4, use_container_width=True)

    st.subheader("Performance Category Analysis")

    filtered_data["performance"] = pd.cut(
        filtered_data["final_score"],
        bins=[0, 50, 75, 100],
        labels=["Low", "Medium", "High"]
    )

    performance_counts = (
        filtered_data["performance"]
        .value_counts()
        .reset_index()
    )

    performance_counts.columns = [
        "Category",
        "Count"
    ]

    fig5 = px.pie(
        performance_counts,
        names="Category",
        values="Count",
        title="Student Performance Categories"
    )

    st.plotly_chart(fig5, use_container_width=True)

    st.subheader("Sleep Hours vs Final Score")

    fig6 = px.box(
        filtered_data,
        x="sleep_hours",
        y="final_score",
        title="Sleep Hours Impact on Performance"
    )

    st.plotly_chart(fig6, use_container_width=True)

with tab3:

    st.subheader("Correlation Heatmap")

    corr = filtered_data.corr(numeric_only=True)

    fig7, ax = plt.subplots(figsize=(8, 5))

    sns.heatmap(
        corr,
        annot=True,
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig7)

    st.subheader("Previous Score vs Final Score")

    fig8 = px.scatter(
        filtered_data,
        x="previous_score",
        y="final_score",
        color="attendance",
        title="Previous Performance vs Final Score"
    )

    st.plotly_chart(fig8, use_container_width=True)

    st.subheader("Student Feature Comparison")

    radar_data = pd.DataFrame(dict(
        r=[
            study_hours,
            attendance,
            sleep_hours,
            previous_score
        ],
        theta=[
            "Study Hours",
            "Attendance",
            "Sleep Hours",
            "Previous Score"
        ]
    ))

    fig9 = px.line_polar(
        radar_data,
        r="r",
        theta="theta",
        line_close=True
    )

    st.plotly_chart(fig9, use_container_width=True)

st.markdown("---")

st.markdown(
    """
    Built with Streamlit, Scikit-learn, Pandas, NumPy,
    Matplotlib, Seaborn, and Plotly
    """
)