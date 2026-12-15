import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Livestock Volume of Production Analytics",
    page_icon="🐄",
    layout="wide",
)

st.title("🐄 Livestock Volume of Production: Descriptive & Predictive Suite")
st.caption(
    "Descriptive analytics, volume forecasting, model comparison matrix, and ROC / confusion matrix evaluation."
)


@st.cache_data
def load_sample_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    years = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    regions = [
        ("Region I", 1.00),
        ("Region III", 1.95),
        ("Region IV-A", 1.75),
        ("Region VI", 1.25),
        ("Region X", 1.15),
    ]
    livestock_types = [
        ("Hog", 22000.0, 0.045),
        ("Cattle", 5400.0, 0.032),
        ("Carabao", 2100.0, 0.015),
        ("Goat", 1450.0, 0.028),
    ]

    rows = []
    for y_idx, year in enumerate(years):
        for region, r_mult in regions:
            for l_type, base_vol, growth in livestock_types:
                trend = base_vol * ((1.0 + growth) ** y_idx) * r_mult
                noise = rng.normal(0.0, 0.07) * trend
                vol = max(200.0, round(trend + noise, 2))
                rows.append(
                    {
                        "Year": year,
                        "Region": region,
                        "Livestock_Type": l_type,
                        "Volume_Metric_Tons": vol,
                    }
                )
    return pd.DataFrame(rows)


# --- Sidebar: Upload & Filters ---
st.sidebar.header("Data & Global Filters")
uploaded_file = st.sidebar.file_uploader("Upload CSV (optional)", type=["csv"])

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)
else:
    raw_df = load_sample_data()
    st.sidebar.info(
        "Using built-in sample dataset. Expected columns: `Year`, `Region`, `Livestock_Type`, `Volume_Metric_Tons`."
    )

required_cols = {"Year", "Region", "Livestock_Type", "Volume_Metric_Tons"}
if not required_cols.issubset(raw_df.columns):
    st.error(f"Missing required columns: {sorted(required_cols - set(raw_df.columns))}")
    st.stop()

df = raw_df.copy()
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
df["Volume_Metric_Tons"] = pd.to_numeric(df["Volume_Metric_Tons"], errors="coerce")
df["Region"] = df["Region"].astype(str).str.strip()
df["Livestock_Type"] = df["Livestock_Type"].astype(str).str.strip()
df = df.dropna(subset=["Year", "Region", "Livestock_Type", "Volume_Metric_Tons"]).copy()
df["Year"] = df["Year"].astype(int)

all_years = sorted(df["Year"].unique())
all_regions = sorted(df["Region"].unique())
all_livestock = sorted(df["Livestock_Type"].unique())

selected_years = st.sidebar.multiselect("Year(s)", options=all_years, default=all_years)
selected_regions = st.sidebar.multiselect("Region(s)", options=all_regions, default=all_regions)
selected_livestock = st.sidebar.multiselect(
    "Livestock Type(s)", options=all_livestock, default=all_livestock
)

filtered_df = df[
    df["Year"].isin(selected_years)
    & df["Region"].isin(selected_regions)
    & df["Livestock_Type"].isin(selected_livestock)
].copy()

if filtered_df.empty:
    st.warning("No rows match the current filter selection.")
    st.stop()

# Feature engineering for ML models
filtered_df = filtered_df.sort_values(["Region", "Livestock_Type", "Year"]).reset_index(drop=True)
filtered_df["Prev_Year_Volume"] = filtered_df.groupby(["Region", "Livestock_Type"])[
    "Volume_Metric_Tons"
].shift(1)
filtered_df["Prev_Year_Volume"] = (
    filtered_df["Prev_Year_Volume"]
    .fillna(filtered_df.groupby("Livestock_Type")["Volume_Metric_Tons"].transform("median"))
    .fillna(filtered_df["Volume_Metric_Tons"])
)
filtered_df["Years_Since_Start"] = filtered_df["Year"] - filtered_df["Year"].min()

# --- Main Tabs ---
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Descriptive Analytics",
        "🔮 Predictive Analytics",
        "📋 Comparison Matrix",
        "📈 ROC & Confusion Matrix",
    ]
)

# ==============================================================================
# TAB 1: DESCRIPTIVE ANALYTICS
# ==============================================================================
with tab1:
    total_vol = filtered_df["Volume_Metric_Tons"].sum()
    avg_vol = filtered_df["Volume_Metric_Tons"].mean()
    med_vol = filtered_df["Volume_Metric_Tons"].median()
    top_type = filtered_df.groupby("Livestock_Type")["Volume_Metric_Tons"].sum().idxmax()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Volume", f"{total_vol:,.2f} MT")
    k2.metric("Mean Volume / Record", f"{avg_vol:,.2f} MT")
    k3.metric("Median Volume / Record", f"{med_vol:,.2f} MT")
    k4.metric("Top Livestock Category", top_type)

    st.divider()
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Production Trend by Year")
        yearly_df = filtered_df.groupby(["Year", "Livestock_Type"], as_index=False)[
            "Volume_Metric_Tons"
        ].sum()
        fig_trend = px.line(
            yearly_df,
            x="Year",
            y="Volume_Metric_Tons",
            color="Livestock_Type",
            markers=True,
            labels={"Volume_Metric_Tons": "Volume (MT)", "Livestock_Type": "Livestock"},
        )
        fig_trend.update_xaxes(type="category")
        st.plotly_chart(fig_trend, use_container_width=True)

    with c2:
        st.subheader("Volume by Region & Livestock")
        reg_df = filtered_df.groupby(["Region", "Livestock_Type"], as_index=False)[
            "Volume_Metric_Tons"
        ].sum()
        fig_reg = px.bar(
            reg_df,
            x="Region",
            y="Volume_Metric_Tons",
            color="Livestock_Type",
            barmode="group",
            labels={"Volume_Metric_Tons": "Volume (MT)", "Livestock_Type": "Livestock"},
        )
        st.plotly_chart(fig_reg, use_container_width=True)

    st.subheader("Summary Statistics by Livestock Type")
    summary_stats = (
        filtered_df.groupby("Livestock_Type")["Volume_Metric_Tons"]
        .agg(["count", "sum", "mean", "std", "min", "max"])
        .rename(
            columns={
                "count": "Records",
                "sum": "Total (MT)",
                "mean": "Mean (MT)",
                "std": "Std Dev (MT)",
                "min": "Min (MT)",
                "max": "Max (MT)",
            }
        )
        .round(2)
    )
    st.dataframe(summary_stats, use_container_width=True)

    st.subheader("Filtered Dataset")
    st.dataframe(filtered_df, use_container_width=True)
    st.download_button(
        label="Download Filtered CSV",
        data=filtered_df.to_csv(index=False).encode("utf-8"),
        file_name="livestock_filtered_data.csv",
        mime="text/csv",
    )


# Helper: build regression models
@st.cache_data
def fit_regression_suite(d: pd.DataFrame):
    feature_cols = ["Year", "Years_Since_Start", "Prev_Year_Volume", "Region", "Livestock_Type"]
    X = d[feature_cols]
    y = d["Volume_Metric_Tons"]

    test_size = 0.25 if len(d) >= 12 else 0.2
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["Year", "Years_Since_Start", "Prev_Year_Volume"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["Region", "Livestock_Type"]),
        ]
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    metrics_rows = []
    fitted_pipes = {}
    test_predictions = {}

    for name, estimator in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = float(np.sqrt(np.mean((y_test - preds) ** 2)))
        r2 = r2_score(y_test, preds) if len(y_test) > 1 else np.nan

        metrics_rows.append(
            {
                "Model": name,
                "MAE (MT)": round(mae, 2),
                "RMSE (MT)": round(rmse, 2),
                "R² Score": round(r2, 4) if pd.notna(r2) else None,
            }
        )
        fitted_pipes[name] = pipe
        test_predictions[name] = preds

    metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSE (MT)").reset_index(drop=True)
    return metrics_df, fitted_pipes, X_test, y_test, test_predictions


if len(filtered_df) < 6:
    st.warning("Select more filters or upload a dataset with at least 6 rows to train ML models.")
    st.stop()

reg_metrics_df, reg_pipes, X_test_reg, y_test_reg, test_preds_reg = fit_regression_suite(
    filtered_df
)
ordered_model_names = reg_metrics_df["Model"].tolist()
best_reg_name = ordered_model_names[0]

# ==============================================================================
# TAB 2: PREDICTIVE ANALYTICS
# ==============================================================================
with tab2:
    st.subheader("Future Production Volume Forecast")
    f_col1, f_col2, f_col3 = st.columns(3)
    forecast_model_name = f_col1.selectbox(
        "Forecasting Model",
        options=ordered_model_names,
        index=0,
    )
    horizon_years = f_col2.slider("Forecast Horizon (Years)", min_value=1, max_value=5, value=3)
    target_region = f_col3.selectbox("Target Region", options=selected_regions)

    active_pipe = reg_pipes[forecast_model_name]
    max_year = int(filtered_df["Year"].max())
    min_year = int(filtered_df["Year"].min())

    future_rows = []
    for l_type in selected_livestock:
        sub = filtered_df[
            (filtered_df["Region"] == target_region)
            & (filtered_df["Livestock_Type"] == l_type)
        ].sort_values("Year")

        if sub.empty:
            sub = filtered_df[filtered_df["Livestock_Type"] == l_type].sort_values("Year")

        last_vol = float(sub["Volume_Metric_Tons"].iloc[-1])

        for step in range(1, horizon_years + 1):
            yr = max_year + step
            row_df = pd.DataFrame(
                [
                    {
                        "Year": yr,
                        "Years_Since_Start": yr - min_year,
                        "Prev_Year_Volume": last_vol,
                        "Region": target_region,
                        "Livestock_Type": l_type,
                    }
                ]
            )
            pred_vol = max(0.0, float(active_pipe.predict(row_df)[0]))
            future_rows.append(
                {
                    "Year": yr,
                    "Region": target_region,
                    "Livestock_Type": l_type,
                    "Predicted_Volume_MT": round(pred_vol, 2),
                }
            )
            last_vol = pred_vol

    forecast_df = pd.DataFrame(future_rows)

    hist_plot = (
        filtered_df[filtered_df["Region"] == target_region]
        .groupby(["Year", "Livestock_Type"], as_index=False)["Volume_Metric_Tons"]
        .sum()
    )
    hist_plot["Series"] = "Historical"
    hist_plot = hist_plot.rename(columns={"Volume_Metric_Tons": "Volume_MT"})

    fut_plot = forecast_df.rename(columns={"Predicted_Volume_MT": "Volume_MT"})
    fut_plot["Series"] = f"Forecast ({forecast_model_name})"

    combined_plot = pd.concat([hist_plot, fut_plot], ignore_index=True)

    fig_fc = px.line(
        combined_plot,
        x="Year",
        y="Volume_MT",
        color="Livestock_Type",
        line_dash="Series",
        markers=True,
        title=f"Historical vs. Forecasted Volume — {target_region}",
        labels={"Volume_MT": "Volume (Metric Tons)"},
    )
    fig_fc.update_xaxes(type="category")
    st.plotly_chart(fig_fc, use_container_width=True)
    st.dataframe(forecast_df, use_container_width=True)

    st.divider()
    st.subheader("Interactive Scenario Simulator (Single Prediction)")
    s1, s2, s3, s4 = st.columns(4)
    sim_year = s1.number_input(
        "Target Year", min_value=max_year, max_value=max_year + 15, value=max_year + 1
    )
    sim_region = s2.selectbox("Simulator Region", options=all_regions, key="sim_reg")
    sim_livestock = s3.selectbox("Simulator Livestock", options=all_livestock, key="sim_liv")
    sim_prev_vol = s4.number_input(
        "Prior Year Volume (MT)",
        min_value=0.0,
        value=float(filtered_df["Volume_Metric_Tons"].median()),
        step=500.0,
    )

    sim_input = pd.DataFrame(
        [
            {
                "Year": int(sim_year),
                "Years_Since_Start": int(sim_year) - min_year,
                "Prev_Year_Volume": float(sim_prev_vol),
                "Region": sim_region,
                "Livestock_Type": sim_livestock,
            }
        ]
    )
    sim_pred = max(0.0, float(active_pipe.predict(sim_input)[0]))
    st.success(
        f"**Predicted Volume ({forecast_model_name}):** {sim_pred:,.2f} MT for **{sim_livestock}** in **{sim_region}** ({int(sim_year)})."
    )

# ==============================================================================
# TAB 3: COMPARISON MATRIX
# ==============================================================================
with tab3:
    st.subheader("Regression Model Comparison Matrix (Volume Forecasting)")
    st.markdown(
        "Lower **MAE** and **RMSE** indicate closer predictions; higher **R²** indicates greater explained variance."
    )
    st.dataframe(reg_metrics_df, use_container_width=True)

    fig_comp = px.bar(
        reg_metrics_df.melt(
            id_vars="Model",
            value_vars=["MAE (MT)", "RMSE (MT)"],
            var_name="Metric",
            value_name="Error (MT)",
        ),
        x="Model",
        y="Error (MT)",
        color="Metric",
        barmode="group",
        title="Error Comparison Across Regression Models",
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    st.subheader("Actual vs. Predicted Values (Test Split)")
    avp_df = pd.DataFrame(
        {
            "Actual_MT": y_test_reg.values,
            "Predicted_MT": test_preds_reg[best_reg_name],
        }
    )
    fig_avp = px.scatter(
        avp_df,
        x="Actual_MT",
        y="Predicted_MT",
        title=f"{best_reg_name}: Actual vs. Predicted (MT)",
        labels={"Actual_MT": "Actual Volume (MT)", "Predicted_MT": "Predicted Volume (MT)"},
    )
    min_val = min(avp_df["Actual_MT"].min(), avp_df["Predicted_MT"].min())
    max_val = max(avp_df["Actual_MT"].max(), avp_df["Predicted_MT"].max())
    fig_avp.add_trace(
        go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            name="Ideal Fit (y = x)",
            line=dict(dash="dash"),
        )
    )
    st.plotly_chart(fig_avp, use_container_width=True)

# ==============================================================================
# TAB 4: ROC CURVE & CONFUSION MATRIX
# ==============================================================================
with tab4:
    st.subheader("High-Production Classification: ROC Curve & Confusion Matrix")
    st.markdown(
        "Classifies records as **High Volume (1)** vs. **Standard Volume (0)** relative to a volume threshold, "
        "then evaluates threshold trade-offs via **ROC / AUC** and the **Confusion Matrix**."
    )

    default_cutoff = float(filtered_df["Volume_Metric_Tons"].median())
    min_vol = float(filtered_df["Volume_Metric_Tons"].min())
    max_vol = float(filtered_df["Volume_Metric_Tons"].max())

    if min_vol >= max_vol:
        st.warning("Not enough variance in Volume_Metric_Tons to split into two classes.")
        st.stop()

    c_ctrl1, c_ctrl2 = st.columns(2)
    volume_threshold = c_ctrl1.slider(
        "High-Volume Target Cutoff (MT)",
        min_value=min_vol,
        max_value=max_vol,
        value=default_cutoff,
        step=max(1.0, round((max_vol - min_vol) / 100, 2)),
    )
    prob_threshold = c_ctrl2.slider(
        "Classification Probability Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
    )

    clf_df = filtered_df.copy()
    clf_df["High_Volume_Target"] = (clf_df["Volume_Metric_Tons"] >= volume_threshold).astype(int)

    class_counts = clf_df["High_Volume_Target"].value_counts()
    if len(class_counts) < 2 or class_counts.min() < 4:
        st.warning(
            "Adjust the High-Volume Target Cutoff (or widen filters) so both positive (1) and negative (0) classes have at least 4 samples."
        )
        st.stop()

    X_clf = clf_df[["Year", "Years_Since_Start", "Prev_Year_Volume", "Region", "Livestock_Type"]]
    y_clf = clf_df["High_Volume_Target"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_clf, y_clf, test_size=0.30, random_state=42, stratify=y_clf
    )

    clf_prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["Year", "Years_Since_Start", "Prev_Year_Volume"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["Region", "Livestock_Type"]),
        ]
    )

    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=200, random_state=42),
        "Gradient Boosting Classifier": GradientBoostingClassifier(random_state=42),
    }

    clf_summary_rows = []
    roc_traces = []
    proba_map = {}

    for name, est in classifiers.items():
        pipe = Pipeline([("prep", clf_prep), ("clf", est)])
        pipe.fit(X_tr, y_tr)
        probs = pipe.predict_proba(X_te)[:, 1]
        preds = (probs >= prob_threshold).astype(int)

        auc_val = roc_auc_score(y_te, probs)
        fpr, tpr, _ = roc_curve(y_te, probs)

        roc_traces.append((name, fpr, tpr, auc_val))
        proba_map[name] = (probs, preds)

        clf_summary_rows.append(
            {
                "Classifier": name,
                "ROC AUC": round(auc_val, 4),
                "Accuracy": round(accuracy_score(y_te, preds), 4),
                "Precision": round(precision_score(y_te, preds, zero_division=0), 4),
                "Recall": round(recall_score(y_te, preds, zero_division=0), 4),
                "F1 Score": round(f1_score(y_te, preds, zero_division=0), 4),
            }
        )

    clf_matrix_df = pd.DataFrame(clf_summary_rows).sort_values("ROC AUC", ascending=False).reset_index(drop=True)
    st.subheader("Classifier Comparison Matrix")
    st.dataframe(clf_matrix_df, use_container_width=True)

    r_col1, r_col2 = st.columns(2)

    with r_col1:
        st.subheader("ROC Curve Comparison")
        fig_roc = go.Figure()
        for name, fpr, tpr, auc_val in roc_traces:
            fig_roc.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"{name} (AUC = {auc_val:.3f})",
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Chance (AUC = 0.500)",
                line=dict(dash="dash"),
            )
        )
        fig_roc.update_layout(
            xaxis_title="False Positive Rate (1 - Specificity)",
            yaxis_title="True Positive Rate (Sensitivity)",
            xaxis=dict(range=[0, 1], constrain="domain"),
            yaxis=dict(range=[0, 1], scaleanchor="x", scaleratio=1),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with r_col2:
        st.subheader("Confusion Matrix")
        ordered_clf_names = clf_matrix_df["Classifier"].tolist()
        selected_clf = st.selectbox(
            "Select Classifier for Matrix",
            options=ordered_clf_names,
            index=0,
        )
        _, sel_preds = proba_map[selected_clf]
        cm = confusion_matrix(y_te, sel_preds, labels=[0, 1])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
            x=["Standard (0)", "High Volume (1)"],
            y=["Standard (0)", "High Volume (1)"],
            aspect="auto",
        )
        st.plotly_chart(fig_cm, use_container_width=True)
