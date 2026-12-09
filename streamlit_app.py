import streamlit as st
import pandas as pd
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Livestock Volume of Production",
    page_icon="🐄",
    layout="wide"
)

st.title("🐄 Livestock Volume of Production Dashboard")
st.markdown("Monitor, filter, and analyze livestock production volumes across regions and years.")

# Sample dataset generator (used if no CSV is uploaded)
@st.cache_data
def load_sample_data():
    data = {
        "Year": [2021, 2021, 2021, 2021, 2022, 2022, 2022, 2022, 2023, 2023, 2023, 2023, 2024, 2024, 2024, 2024] * 2,
        "Region": ["Region I", "Region III", "Region IV-A", "Region VI"] * 8,
        "Livestock_Type": (["Hog"] * 16) + (["Cattle"] * 16),
        "Volume_Metric_Tons": [
            12500, 34200, 28900, 19400,
            13100, 31500, 29400, 20100,
            14200, 33800, 30500, 21300,
            15000, 35100, 31800, 22400,
            4200, 5100, 4800, 6300,
            4350, 5250, 4900, 6500,
            4500, 5400, 5100, 6750,
            4650, 5600, 5300, 6900
        ]
    }
    return pd.DataFrame(data)

# Sidebar: Data Upload & Filters
st.sidebar.header("Data & Filters")
uploaded_file = st.sidebar.file_uploader("Upload your CSV (optional)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    df = load_sample_data()
    st.sidebar.info("Using sample dataset. Upload a CSV with columns: `Year`, `Region`, `Livestock_Type`, `Volume_Metric_Tons`.")

# Validate required columns
required_cols = {"Year", "Region", "Livestock_Type", "Volume_Metric_Tons"}
if not required_cols.issubset(df.columns):
    st.error(f"CSV must contain the following columns: {', '.join(required_cols)}")
    st.stop()

# Filter widgets
selected_years = st.sidebar.multiselect(
    "Select Year(s)",
    options=sorted(df["Year"].unique()),
    default=sorted(df["Year"].unique())
)

selected_regions = st.sidebar.multiselect(
    "Select Region(s)",
    options=sorted(df["Region"].unique()),
    default=sorted(df["Region"].unique())
)

selected_livestock = st.sidebar.multiselect(
    "Select Livestock Type(s)",
    options=sorted(df["Livestock_Type"].unique()),
    default=sorted(df["Livestock_Type"].unique())
)

# Apply filters
filtered_df = df[
    (df["Year"].isin(selected_years)) &
    (df["Region"].isin(selected_regions)) &
    (df["Livestock_Type"].isin(selected_livestock))
]

if filtered_df.empty:
    st.warning("No data matches your current filter selection.")
    st.stop()

# KPI Metrics
total_volume = filtered_df["Volume_Metric_Tons"].sum()
avg_volume = filtered_df["Volume_Metric_Tons"].mean()
top_livestock = (
    filtered_df.groupby("Livestock_Type")["Volume_Metric_Tons"]
    .sum()
    .idxmax()
)

col1, col2, col3 = st.columns(3)
col1.metric("Total Production Volume", f"{total_volume:,.2f} MT")
col2.metric("Average Volume per Record", f"{avg_volume:,.2f} MT")
col3.metric("Top Producing Livestock", top_livestock)

st.divider()

# Visualizations
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("Production Trend by Year")
    trend_df = filtered_df.groupby(["Year", "Livestock_Type"], as_index=False)["Volume_Metric_Tons"].sum()
    fig_line = px.line(
        trend_df,
        x="Year",
        y="Volume_Metric_Tons",
        color="Livestock_Type",
        markers=True,
        labels={"Volume_Metric_Tons": "Volume (Metric Tons)", "Livestock_Type": "Livestock"}
    )
    fig_line.update_xaxes(type="category")
    st.plotly_chart(fig_line, use_container_width=True)

with chart_col2:
    st.subheader("Production Share by Region")
    region_df = filtered_df.groupby(["Region", "Livestock_Type"], as_index=False)["Volume_Metric_Tons"].sum()
    fig_bar = px.bar(
        region_df,
        x="Region",
        y="Volume_Metric_Tons",
        color="Livestock_Type",
        barmode="group",
        labels={"Volume_Metric_Tons": "Volume (Metric Tons)", "Livestock_Type": "Livestock"}
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# Data Table & Download
st.subheader("Filtered Production Data")
st.dataframe(filtered_df, use_container_width=True)

csv_export = filtered_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Filtered Data as CSV",
    data=csv_export,
    file_name="filtered_livestock_production.csv",
    mime="text/csv"
)
