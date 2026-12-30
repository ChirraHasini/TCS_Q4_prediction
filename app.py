
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="TCS Financial Intelligence",
    page_icon="📊",
    layout="wide"
)


# ==================================================
# 2. DESIGN
# ==================================================

st.markdown("""
<style>
.main-title {
    font-size: 35px;
    font-weight: 800;
    color: #1769AA;
}
.subtitle {
    color: gray;
    font-size: 15px;
}
div[data-testid="stMetric"] {
    background-color: rgba(100, 149, 237, 0.08);
    padding: 14px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. CONSTANTS AND SAMPLE DATA
# ==================================================

METRICS = [
    "Revenue_Cr",
    "Net_Profit_Cr",
    "Operating_Margin",
    "EPS"
]

METRIC_LABELS = {
    "Revenue_Cr": "Revenue",
    "Net_Profit_Cr": "Net Profit",
    "Operating_Margin": "Operating Margin",
    "EPS": "Earnings Per Share"
}

sample_data = pd.DataFrame({
    "Quarter": ["Q1", "Q2", "Q3"],
    "Revenue_Cr": [63437, 65799, 67087],
    "Net_Profit_Cr": [12760, 12904, 13438],
    "Operating_Margin": [24.5, 25.2, 25.2],
    "EPS": [35.27, 35.65, 37.14]
})


# ==================================================
# 4. HEADER
# ==================================================

st.markdown(
    '<div class="main-title">📊 TCS Financial Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Based Quarterly Financial Analysis and Q4 Prediction System</div>',
    unsafe_allow_html=True
)

st.write("")

st.info(
    "Analyze quarterly financial performance and estimate "
    "TCS fourth-quarter results using machine learning."
)

st.warning(
    "Predictions are experimental estimates based on limited "
    "quarterly data. They are not official TCS results."
)


# ==================================================
# 5. SIDEBAR - DATASET
# ==================================================

st.sidebar.title("Dashboard Controls")

st.sidebar.subheader("Dataset Settings")

data_option = st.sidebar.radio(
    "Select Data Source",
    ["Sample Dataset", "Upload CSV Dataset"]
)

if data_option == "Sample Dataset":

    df = sample_data.copy()

else:

    uploaded_file = st.sidebar.file_uploader(
        "Upload Quarterly Results CSV",
        type=["csv"]
    )

    if uploaded_file is None:
        st.info("Upload your TCS quarterly CSV file to continue.")
        st.stop()

    try:
        df = pd.read_csv(uploaded_file)

    except Exception:
        st.error("Unable to read CSV file.")
        st.stop()


# ==================================================
# 6. DATA VALIDATION
# ==================================================

required_columns = [
    "Quarter",
    "Revenue_Cr",
    "Net_Profit_Cr",
    "Operating_Margin",
    "EPS"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

df = df[required_columns].copy()

df["Quarter"] = (
    df["Quarter"].astype(str).str.strip().str.upper()
)

if df["Quarter"].tolist() != ["Q1", "Q2", "Q3"]:
    st.error(
        "CSV must contain exactly Q1, Q2 and Q3 in order."
    )
    st.stop()

try:
    for metric in METRICS:
        df[metric] = pd.to_numeric(
            df[metric], errors="raise"
        )
except (ValueError, TypeError):
    st.error("Financial values must be numeric.")
    st.stop()

if df[METRICS].isna().any().any():
    st.error("Missing financial values found.")
    st.stop()

if not np.isfinite(df[METRICS].to_numpy()).all():
    st.error("Invalid infinite values found.")
    st.stop()

if (df[METRICS] < 0).any().any():
    st.error("Financial values cannot be negative.")
    st.stop()

if (df["Operating_Margin"] > 100).any():
    st.error("Operating margin cannot exceed 100%.")
    st.stop()

if (df["EPS"] <= 0).any():
    st.error("EPS must be greater than zero.")
    st.stop()

st.sidebar.success("Dataset validated")


# ==================================================
# 7. SIDEBAR - ADVANCED FILTERS
# ==================================================

st.sidebar.divider()
st.sidebar.subheader("Advanced Filters")

financial_year = st.sidebar.selectbox(
    "Financial Year",
    [
        "FY 2025-26",
        "FY 2026-27",
        "Other / Custom"
    ]
)

selected_metrics = st.sidebar.multiselect(
    "Select Financial Metrics",
    METRICS,
    default=METRICS,
    format_func=lambda x: METRIC_LABELS[x]
)

growth_filter = st.sidebar.selectbox(
    "Revenue Growth Direction",
    [
        "All",
        "Increasing",
        "Decreasing",
        "Stable"
    ]
)

stable_tolerance = st.sidebar.slider(
    "Stable Growth Tolerance (%)",
    min_value=0.0,
    max_value=10.0,
    value=1.0,
    step=0.5
)

min_revenue = st.sidebar.number_input(
    "Minimum Revenue (₹ Cr)",
    min_value=0.0,
    value=0.0,
    step=1000.0
)

min_profit = st.sidebar.number_input(
    "Minimum Net Profit (₹ Cr)",
    min_value=0.0,
    value=0.0,
    step=500.0
)

min_eps = st.sidebar.number_input(
    "Minimum EPS (₹)",
    min_value=0.0,
    value=0.0,
    step=1.0
)

st.sidebar.divider()

prediction_method = st.sidebar.selectbox(
    "Machine Learning Model",
    [
        "Linear Regression",
        "Moving Average"
    ]
)

adjustment = st.sidebar.slider(
    "Prediction Scenario Adjustment (%)",
    min_value=-20,
    max_value=20,
    value=0,
    step=1
)

st.sidebar.caption(
    "Scenario adjustment changes the calculated forecast "
    "by the selected percentage. It is not a model prediction."
)


# ==================================================
# 8. APPLY FILTERS
# ==================================================

analysis_df = df.copy()

analysis_df["Revenue_Growth"] = (
    analysis_df["Revenue_Cr"].pct_change() * 100
)

analysis_df["Profit_Growth"] = (
    analysis_df["Net_Profit_Cr"].pct_change() * 100
)

analysis_df["EPS_Growth"] = (
    analysis_df["EPS"].pct_change() * 100
)

filtered_df = analysis_df.copy()

filtered_df = filtered_df[
    (filtered_df["Revenue_Cr"] >= min_revenue) &
    (filtered_df["Net_Profit_Cr"] >= min_profit) &
    (filtered_df["EPS"] >= min_eps)
]

if growth_filter == "Increasing":
    filtered_df = filtered_df[
        filtered_df["Revenue_Growth"] > 0
    ]

elif growth_filter == "Decreasing":
    filtered_df = filtered_df[
        filtered_df["Revenue_Growth"] < 0
    ]

elif growth_filter == "Stable":
    filtered_df = filtered_df[
        filtered_df["Revenue_Growth"].abs() <= stable_tolerance
    ]


# ==================================================
# 9. NAVIGATION
# ==================================================

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate Dashboard",
    [
        "Dashboard",
        "Data Explorer",
        "Q4 Prediction",
        "Performance Analysis",
        "Reports"
    ]
)


# ==================================================
# 10. CALCULATE PREDICTIONS
# ==================================================

X = np.array([1, 2, 3]).reshape(-1, 1)

predictions = {}
model_objects = {}

for metric in METRICS:

    y = df[metric].values

    if prediction_method == "Linear Regression":

        model = LinearRegression()

        model.fit(X, y)

        forecast = model.predict(
            np.array([[4]])
        )[0]

        model_objects[metric] = model

    else:

        forecast = np.mean(y[-2:])

        model_objects[metric] = None

    forecast = forecast * (1 + adjustment / 100)

    predictions[metric] = max(0, float(forecast))


# ==================================================
# 11. PAGE 1 - DASHBOARD
# ==================================================

if page == "Dashboard":

    st.header("1. Financial Dashboard")

    st.caption(
        f"Financial Year: {financial_year}"
    )

    st.subheader("Latest Quarterly Performance")

    latest = df.iloc[-1]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Q3 Revenue",
        f"₹{latest['Revenue_Cr']:,.2f} Cr"
    )

    c2.metric(
        "Q3 Net Profit",
        f"₹{latest['Net_Profit_Cr']:,.2f} Cr"
    )

    c3.metric(
        "Operating Margin",
        f"{latest['Operating_Margin']:.2f}%"
    )

    c4.metric(
        "EPS",
        f"₹{latest['EPS']:.2f}"
    )

    st.divider()

    st.subheader("Q4 Forecast Summary")

    a, b = st.columns(2)

    a.metric(
        "Predicted Revenue",
        f"₹{predictions['Revenue_Cr']:,.2f} Cr"
    )

    b.metric(
        "Predicted Net Profit",
        f"₹{predictions['Net_Profit_Cr']:,.2f} Cr"
    )

    a, b = st.columns(2)

    a.metric(
        "Predicted Operating Margin",
        f"{predictions['Operating_Margin']:.2f}%"
    )

    b.metric(
        "Predicted EPS",
        f"₹{predictions['EPS']:.2f}"
    )

    st.divider()

    st.subheader("Revenue and Profit Trends")

    trend_df = df.melt(
        id_vars="Quarter",
        value_vars=["Revenue_Cr", "Net_Profit_Cr"],
        var_name="Metric",
        value_name="Value"
    )

    fig = px.line(
        trend_df,
        x="Quarter",
        y="Value",
        color="Metric",
        markers=True,
        title="Quarterly Revenue and Net Profit"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Financial Metric Overview")

    overview = df[METRICS].describe().T

    overview.index = [
        METRIC_LABELS[x] for x in overview.index
    ]

    st.dataframe(
        overview.round(2),
        use_container_width=True
    )


# ==================================================
# 12. PAGE 2 - DATA EXPLORER
# ==================================================

elif page == "Data Explorer":

    st.header("2. Data Explorer")

    st.write(
        "Explore quarterly data using the selected filters."
    )

    st.subheader("Filter Summary")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Quarters",
        len(df)
    )

    c2.metric(
        "Matching Quarters",
        len(filtered_df)
    )

    c3.metric(
        "Selected Metrics",
        len(selected_metrics)
    )

    if not selected_metrics:

        st.warning("Select at least one financial metric.")

    else:

        display_columns = ["Quarter"] + selected_metrics

        st.dataframe(
            filtered_df[display_columns],
            use_container_width=True,
            hide_index=True
        )

    st.subheader("Quarterly Growth Table")

    growth_columns = [
        "Quarter",
        "Revenue_Growth",
        "Profit_Growth",
        "EPS_Growth"
    ]

    st.dataframe(
        analysis_df[growth_columns].round(2),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Filtered Data Visualization")

    if selected_metrics:

        chart_data = filtered_df.melt(
            id_vars="Quarter",
            value_vars=selected_metrics,
            var_name="Metric",
            value_name="Value"
        )

        chart_data["Metric"] = chart_data["Metric"].map(
            METRIC_LABELS
        )

        fig = px.bar(
            chart_data,
            x="Quarter",
            y="Value",
            color="Metric",
            barmode="group",
            title="Filtered Financial Results"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info("Select metrics to display charts.")


# ==================================================
# 13. PAGE 3 - Q4 PREDICTION
# ==================================================

elif page == "Q4 Prediction":

    st.header("3. Q4 Financial Prediction")

    st.write(
        f"Selected Model: {prediction_method}"
    )

    st.write(
        f"Scenario Adjustment: {adjustment}%"
    )

    if not selected_metrics:

        st.warning("Select financial metrics from the sidebar.")

    else:

        st.subheader("Predicted Financial Results")

        prediction_table = pd.DataFrame([
            {
                "Metric": METRIC_LABELS[m],
                "Q1": df[m].iloc[0],
                "Q2": df[m].iloc[1],
                "Q3": df[m].iloc[2],
                "Predicted Q4": predictions[m]
            }
            for m in selected_metrics
        ])

        st.dataframe(
            prediction_table.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Q4 Prediction Chart")

        prediction_chart = pd.DataFrame({
            "Metric": [
                METRIC_LABELS[m] for m in selected_metrics
            ],
            "Predicted Q4": [
                predictions[m] for m in selected_metrics
            ]
        })

        fig = px.bar(
            prediction_chart,
            x="Metric",
            y="Predicted Q4",
            text_auto=".2f",
            title="Predicted Q4 Financial Results"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    st.subheader("Compare Prediction Models")

    comparison = []

    for metric in METRICS:

        y = df[metric].values

        model = LinearRegression()
        model.fit(X, y)

        lr = model.predict([[4]])[0]

        ma = np.mean(y[-2:])

        comparison.append({
            "Metric": METRIC_LABELS[metric],
            "Linear Regression": lr,
            "Moving Average": ma
        })

    comparison_df = pd.DataFrame(comparison)

    st.dataframe(
        comparison_df.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Model comparison is based on the same three observations. "
        "It does not establish which model is more accurate."
    )


# ==================================================
# 14. PAGE 4 - PERFORMANCE ANALYSIS
# ==================================================

elif page == "Performance Analysis":

    st.header("4. Financial Performance Analysis")

    st.subheader("Quarter-on-Quarter Growth")

    growth_metrics = pd.DataFrame({
        "Quarter": df["Quarter"],
        "Revenue Growth (%)": analysis_df["Revenue_Growth"],
        "Profit Growth (%)": analysis_df["Profit_Growth"],
        "EPS Growth (%)": analysis_df["EPS_Growth"]
    })

    st.dataframe(
        growth_metrics.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Growth Comparison")

    growth_plot = growth_metrics.melt(
        id_vars="Quarter",
        var_name="Growth Type",
        value_name="Growth (%)"
    )

    fig = px.bar(
        growth_plot,
        x="Quarter",
        y="Growth (%)",
        color="Growth Type",
        barmode="group",
        title="Quarterly Growth Comparison"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Revenue vs Net Profit")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["Quarter"],
            y=df["Revenue_Cr"],
            mode="lines+markers",
            name="Revenue"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["Quarter"],
            y=df["Net_Profit_Cr"],
            mode="lines+markers",
            name="Net Profit",
            yaxis="y2"
        )
    )

    fig.update_layout(
        title="Revenue and Profit Comparison",
        xaxis_title="Quarter",
        yaxis_title="Revenue (₹ Cr)",
        yaxis2=dict(
            title="Net Profit (₹ Cr)",
            overlaying="y",
            side="right"
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Financial Insights")

    revenue_growth = (
        (df["Revenue_Cr"].iloc[-1] /
         df["Revenue_Cr"].iloc[0]) - 1
    ) * 100

    profit_growth = (
        (df["Net_Profit_Cr"].iloc[-1] /
         df["Net_Profit_Cr"].iloc[0]) - 1
    ) * 100

    eps_growth = (
        (df["EPS"].iloc[-1] /
         df["EPS"].iloc[0]) - 1
    ) * 100

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Revenue Growth Q1-Q3",
        f"{revenue_growth:.2f}%"
    )

    c2.metric(
        "Profit Growth Q1-Q3",
        f"{profit_growth:.2f}%"
    )

    c3.metric(
        "EPS Growth Q1-Q3",
        f"{eps_growth:.2f}%"
    )


# ==================================================
# 15. PAGE 5 - REPORTS
# ==================================================

elif page == "Reports":

    st.header("5. Financial Reports")

    st.subheader("Complete Quarterly Dataset")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Prediction Report")

    report = df.copy()

    q4_row = {
        "Quarter": "Q4 Predicted"
    }

    for metric in METRICS:

        q4_row[metric] = predictions[metric]

    report = pd.concat(
        [report, pd.DataFrame([q4_row])],
        ignore_index=True
    )

    st.dataframe(
        report.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "📥 Download Complete Financial Report",
        data=report.to_csv(index=False).encode("utf-8"),
        file_name="TCS_Q4_Financial_Report.csv",
        mime="text/csv"
    )

    st.divider()

    st.subheader("Download Model Comparison")

    model_report = []

    for metric in METRICS:

        model = LinearRegression()

        model.fit(X, df[metric].values)

        lr = model.predict([[4]])[0]

        ma = df[metric].iloc[-2:].mean()

        model_report.append({
            "Metric": METRIC_LABELS[metric],
            "Linear Regression": lr,
            "Moving Average": ma
        })

    model_report = pd.DataFrame(model_report)

    st.download_button(
        "📥 Download Model Comparison CSV",
        data=model_report.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="TCS_Model_Comparison.csv",
        mime="text/csv"
    )

    st.divider()

    st.subheader("Model Information")

    st.write("""
    **Linear Regression:** Fits a straight-line trend
    to the available quarterly observations.

    **Moving Average:** Uses the average of Q2 and Q3
    to estimate Q4.

    **Scenario Adjustment:** Allows the user to apply
    a percentage change to the calculated forecast.

    **Data Limitation:** Only three quarterly observations
    are used. No model accuracy or confidence level
    can be reliably established from these observations.
    """)


# ==================================================
# 16. ACTUAL Q4 EVALUATION
# ==================================================

st.sidebar.divider()

st.sidebar.subheader("Actual Q4 Evaluation")

with st.sidebar.expander("Enter Actual Q4 Results"):

    actual_values = {}

    for metric in METRICS:

        actual_values[metric] = st.number_input(
            METRIC_LABELS[metric],
            min_value=0.0,
            value=0.0,
            key=f"actual_{metric}"
        )

    evaluate = st.button(
        "Evaluate Prediction",
        use_container_width=True
    )

    if evaluate:

        if any(v <= 0 for v in actual_values.values()):

            st.error("Enter all four actual Q4 values.")

        else:

            results = []

            for metric in METRICS:

                actual = actual_values[metric]
                predicted = predictions[metric]

                error = abs(actual - predicted)

                percentage_error = (
                    error / actual
                ) * 100

                results.append({
                    "Metric": METRIC_LABELS[metric],
                    "Actual": actual,
                    "Predicted": predicted,
                    "Absolute Error": error,
                    "Percentage Error (%)": percentage_error
                })

            st.session_state["evaluation_results"] = pd.DataFrame(
                results
            )


if "evaluation_results" in st.session_state:

    st.header("Actual vs Predicted Q4 Evaluation")

    st.dataframe(
        st.session_state["evaluation_results"].round(2),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Evaluation Report",
        data=st.session_state["evaluation_results"].to_csv(
            index=False
        ).encode("utf-8"),
        file_name="TCS_Q4_Evaluation.csv",
        mime="text/csv"
    )


# ==================================================
# 17. FOOTER
# ==================================================

st.divider()

st.caption(
    "TCS Financial Intelligence | AI-Based Q4 Prediction"
)

st.caption(
    "Educational project. Not affiliated with TCS. "
    "Forecasts are experimental estimates and are not "
    "financial advice or official company guidance."
)

