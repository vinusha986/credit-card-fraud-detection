import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import database
from fraud_engine import FraudDetectionEngine


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="Fraud Detection Intelligence Platform",
    page_icon="🛡️",
    layout="wide"
)

st.markdown("""
<style>

/* Main application background */
.stApp {
    background-color: #f4f7fb;
}

/* Main content spacing */
.block-container {
    padding-top: 1.8rem;
    padding-bottom: 2rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a, #1e293b);
}

section[data-testid="stSidebar"] * {
    color: #f8fafc;
}

/* Main headings */
h1, h2, h3 {
    color: #14213d !important;
    font-weight: 700 !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #ffffff;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #dbe3ee;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
}

[data-testid="stMetricLabel"] {
    color: #475569 !important;
}

[data-testid="stMetricValue"] {
    color: #0f172a !important;
    font-weight: 700 !important;
}

/* Buttons */
.stButton > button {
    background-color: #1d4ed8;
    color: white !important;
    border: none;
    border-radius: 8px;
    padding: 9px 18px;
    font-weight: 600;
    transition: 0.2s;
}

.stButton > button:hover {
    background-color: #1e40af;
    border: none;
}

/* Download buttons */
.stDownloadButton > button {
    background-color: #0f766e;
    color: white !important;
    border-radius: 8px;
    border: none;
}

/* Data tables */
[data-testid="stDataFrame"] {
    border: 1px solid #dbe3ee;
    border-radius: 10px;
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    border-radius: 8px;
}

/* Expanders */
[data-testid="stExpander"] {
    background: #ffffff;
    border: 1px solid #dbe3ee;
    border-radius: 10px;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 10px;
}
/* Force readable text in main dashboard */
[data-testid="stMain"] {
    background-color: #f4f7fb !important;
    color: #1e293b !important;
}

[data-testid="stMain"] p,
[data-testid="stMain"] span,
[data-testid="stMain"] label,
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] li {
    color: #1e293b !important;
}

/* Input boxes */
[data-testid="stMain"] input,
[data-testid="stMain"] textarea {
    background-color: #ffffff !important;
    color: #111827 !important;
    border: 1px solid #cbd5e1 !important;
}

/* Select boxes */
[data-testid="stMain"] [data-baseweb="select"] * {
    color: #111827 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #111827 !important;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}
/* Batch Analysis - File Upload */
[data-testid="stFileUploaderDropzone"] {
    background-color: #ffffff !important;
    border: 2px dashed #64748b !important;
}

[data-testid="stFileUploaderDropzone"] * {
    color: #1e293b !important;
}

/* File upload button */
[data-testid="stFileUploaderDropzone"] button {
    background-color: #1d4ed8 !important;
    color: #ffffff !important;
}

/* Transaction Investigation - Selected Transaction */
[data-testid="stMain"] div[data-baseweb="select"] {
    background-color: #ffffff !important;
}

[data-testid="stMain"] div[data-baseweb="select"] * {
    color: #1e293b !important;
}

[data-testid="stMain"] div[data-baseweb="select"] input {
    color: #1e293b !important;
}

/* Dropdown options */
[role="listbox"] {
    background-color: #ffffff !important;
}

[role="option"] {
    background-color: #ffffff !important;
    color: #1e293b !important;
}

/* Fix Selected Transaction dropdown */
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background-color: #ffffff !important;
    border: 1px solid #64748b !important;
}

[data-testid="stSelectbox"] [data-baseweb="select"] span {
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
}

[data-baseweb="popover"] [role="listbox"] {
    background-color: #ffffff !important;
}

[data-baseweb="popover"] [role="option"] {
    background-color: #ffffff !important;
    color: #111827 !important;
}

[data-baseweb="popover"] [role="option"] * {
    color: #111827 !important;
}

[data-baseweb="popover"] [role="option"][aria-selected="true"] {
    background-color: #dbeafe !important;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD ENGINE AND DATABASE
# --------------------------------------------------

@st.cache_resource
def load_engine():
    database.initialize_database()
    return FraudDetectionEngine()


try:
    engine = load_engine()
except Exception as error:
    st.error(f"Could not load fraud detection engine: {error}")
    st.stop()


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def load_json(path):
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return {}


def to_dataframe(data):
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if data is None:
        return pd.DataFrame()
    if isinstance(data, dict):
        return pd.DataFrame([data])
    return pd.DataFrame(data)


def get_transactions():
    try:
        return to_dataframe(database.get_transactions(limit=1000))
    except Exception as error:
        st.warning(f"Could not load transactions: {error}")
        return pd.DataFrame()


def get_feature_values(row):
    return {
        feature: float(row[feature])
        for feature in engine.features
    }


def show_risk(result):
    risk = result["risk_score"]

    col1, col2, col3 = st.columns(3)

    col1.metric("Prediction", result["prediction_label"])
    col2.metric("Fraud Risk Score", f"{risk:.2f}%")
    col3.metric("Risk Level", result["risk_level"])

    if result["prediction"] == 1:
        st.error("⚠️ High attention: The model classified this transaction as FRAUD.")
    else:
        st.success("The model classified this transaction as GENUINE.")

    st.caption(
        "This is an educational model prediction, not a confirmed banking decision."
    )


def show_shap_explanation(transaction):
    st.subheader("Explainable AI – SHAP Analysis")

    with st.spinner("Calculating feature impacts..."):
        explanation = engine.explain_prediction(transaction, top_n=15)

    if not explanation["success"]:
        st.error("SHAP explanation failed: " + explanation["message"])
        return

    explain_df = explanation["explanation"].copy()

    if explain_df.empty:
        st.warning("No feature explanation is available.")
        return

    st.success("SHAP explanation generated successfully.")

    positive_count = int(
        (explain_df["SHAP impact"] > 0).sum()
    )
    negative_count = int(
        (explain_df["SHAP impact"] < 0).sum()
    )

    c1, c2 = st.columns(2)
    c1.metric("Features increasing fraud prediction", positive_count)
    c2.metric("Features decreasing fraud prediction", negative_count)

    st.markdown("#### Top 15 Feature Impacts")

    chart = px.bar(
        explain_df.sort_values("SHAP impact"),
        x="SHAP impact",
        y="Feature",
        color="Direction",
        orientation="h",
        color_discrete_map={
            "Increases fraud prediction": "#dc2626",
            "Decreases fraud prediction": "#16a34a"
        },
        title="How each feature influenced the model prediction"
    )

    chart.update_layout(
        height=650,
        yaxis_title="Transaction Feature",
        xaxis_title="SHAP Impact"
    )

    st.plotly_chart(chart, use_container_width=True)

    st.markdown("#### Feature Impact Details")
    st.dataframe(
        explain_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Positive SHAP impact pushes the model output toward the fraud class; "
        "negative impact pushes it away. SHAP impact is not a direct percentage "
        "of fraud probability."
    )

    csv = explain_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download SHAP Explanation CSV",
        data=csv,
        file_name="shap_explanation.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

# --------------------------------------------------
# PROFESSIONAL SIDEBAR BRANDING
# --------------------------------------------------

st.sidebar.markdown("""
<div style="
    background: linear-gradient(135deg, #172554, #1d4ed8);
    padding: 22px 14px;
    border-radius: 14px;
    text-align: center;
    margin-bottom: 18px;
">
    <div style="font-size: 42px;">🛡️</div>
    <div style="
        color: white;
        font-size: 19px;
        font-weight: 800;
        margin-top: 8px;
    ">
        FRAUD INTELLIGENCE
    </div>
    <div style="
        color: #dbeafe;
        font-size: 11px;
        margin-top: 6px;
    ">
        AI-POWERED RISK DETECTION
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.caption("PLATFORM NAVIGATION")

pages = [
    "Executive Overview",
    "Single Transaction",
    "Batch Analysis",
    "Transaction Investigation",
    "Case Management",
    "Explainable AI",
    "Model Intelligence",
    "Audit & Reports"
]

page = st.sidebar.radio("Navigation", pages)

st.sidebar.divider()
st.sidebar.write("Model: " + str(engine.model_name))
st.sidebar.write("Threshold: " + str(round(engine.threshold, 3)))


# --------------------------------------------------
# PAGE 1: EXECUTIVE OVERVIEW
# --------------------------------------------------


if page == "Executive Overview":

    st.title("Executive Risk Intelligence")
    st.caption("AI-powered transaction monitoring | Fraud detection and risk analytics")

    df = get_transactions()

    if df.empty:
        st.info("No transactions available yet. Run a prediction first.")

    else:
        # ------------------------------------------
        # DATA PREPARATION
        # ------------------------------------------

        df = df.copy()

        if "prediction" in df.columns:
            df["prediction"] = pd.to_numeric(
                df["prediction"], errors="coerce"
            ).fillna(0).astype(int)
        else:
            df["prediction"] = 0

        if "risk_score" in df.columns:
            df["risk_score"] = pd.to_numeric(
                df["risk_score"], errors="coerce"
            ).fillna(0)
        else:
            df["risk_score"] = 0

        total = len(df)
        fraud_count = int((df["prediction"] == 1).sum())
        genuine_count = total - fraud_count
        fraud_rate = (fraud_count / total * 100) if total else 0
        avg_risk = float(df["risk_score"].mean()) if total else 0

        # ------------------------------------------
        # KPI CARDS
        # ------------------------------------------

        st.markdown("""
        <style>
        .exec-card {
            background: linear-gradient(135deg, #ffffff, #eff6ff);
            padding: 21px;
            border-radius: 13px;
            border: 1px solid #dbeafe;
            box-shadow: 0 3px 12px rgba(15, 23, 42, 0.06);
            min-height: 112px;
        }
        .exec-label {
            color: #475569;
            font-size: 13px;
            font-weight: 600;
            margin-bottom: 10px;
        }
        .exec-value {
            color: #0f172a;
            font-size: 29px;
            font-weight: 800;
        }
        .exec-note {
            color: #64748b;
            font-size: 11px;
            margin-top: 5px;
        }
        .section-heading {
            color: #172554;
            font-size: 19px;
            font-weight: 750;
            margin-top: 15px;
            margin-bottom: 12px;
        }

        </style>
        """, unsafe_allow_html=True)

        st.markdown("### Key Performance Indicators")

        cards = [
            ("TOTAL TRANSACTIONS", f"{total:,}", "All analyzed transactions"),
            ("FRAUD DETECTED", f"{fraud_count:,}", "Transactions flagged as fraud"),
            ("GENUINE TRANSACTIONS", f"{genuine_count:,}", "Transactions classified as genuine"),
            ("FRAUD RATE", f"{fraud_rate:.2f}%", "Fraud predictions / total")
        ]

        columns = st.columns(4)

        for col, (label, value, note) in zip(columns, cards):
            with col:
                st.markdown(f"""
                <div class="exec-card">
                    <div class="exec-label">{label}</div>
                    <div class="exec-value">{value}</div>
                    <div class="exec-note">{note}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("")

        # ------------------------------------------
        # RISK SUMMARY
        # ------------------------------------------

        risk_col1, risk_col2 = st.columns([1, 2])

        with risk_col1:
            st.markdown(f"""
            <div class="exec-card">
                <div class="exec-label">AVERAGE RISK SCORE</div>
                <div class="exec-value">{avg_risk:.2f}%</div>
                <div class="exec-note">Average predicted transaction risk</div>
            </div>
            """, unsafe_allow_html=True)

        with risk_col2:
            if fraud_rate >= 5:
                risk_status = "Elevated fraud prediction rate"
            elif fraud_rate > 0:
                risk_status = "Fraud predictions detected"
            else:
                risk_status = "No fraud predictions in current records"

            st.markdown(f"""
            <div class="exec-card">
                <div class="exec-label">FRAUD MONITORING STATUS</div>
                <div class="exec-value" style="font-size:22px;">
                    {risk_status}
                </div>
                <div class="exec-note">
                    Based on currently stored model predictions
                </div>
            </div>
            """, unsafe_allow_html=True)
       
        # ------------------------------------------
        # CHARTS
        # ------------------------------------------

        st.markdown(
            '<div class="section-heading">Transaction Analytics</div>',
            unsafe_allow_html=True
        )

        left, right = st.columns(2)

        with left:
            fig = px.pie(
                names=["Fraud", "Genuine"],
                values=[fraud_count, genuine_count],
                title="Fraud vs Genuine Transactions",
                hole=0.55,
                color=["Fraud", "Genuine"],
                color_discrete_map={
                    "Fraud": "#ef4444",
                    "Genuine": "#2563eb"
                }
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent+label",
                textfont=dict(color="#ffffff")
            )

            fig.update_layout(
                template="plotly_white",
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                font=dict(color="#0a111d", size=13),
                title_font=dict(color="#0c111a", size=18),
                legend=dict(font=dict(color="#070a0e"))
            )

            st.plotly_chart(fig, use_container_width=True)

        with right:
            if df["risk_score"].notna().any():
                fig = px.histogram(
                    df,
                    x="risk_score",
                    nbins=25,
                    title="Transaction Risk Score Distribution",
                    labels={"risk_score": "Risk Score (%)"},
                    color_discrete_sequence=["#2563eb"]
                )

                fig.update_layout(
                    template="plotly_white",
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                    font=dict(color="#1e293b", size=13),
                    title_font=dict(color="#0f172a", size=18),
                    xaxis=dict(
                        title_font=dict(color="#1e293b"),
                        tickfont=dict(color="#1e293b"),
                        gridcolor="#e2e8f0"
                    ),
                    yaxis=dict(
                        title_font=dict(color="#1e293b"),
                        tickfont=dict(color="#1e293b"),
                        gridcolor="#e2e8f0"
                    )
                )

                st.plotly_chart(fig, use_container_width=True)


        # ------------------------------------------
        # FRAUD AMOUNT ANALYSIS
        # ------------------------------------------

        if "amount" in df.columns:
            df["amount"] = pd.to_numeric(
                df["amount"], errors="coerce"
            )

            fraud_amount = df.loc[
                df["prediction"] == 1, "amount"
            ].sum()

            genuine_amount = df.loc[
                df["prediction"] == 0, "amount"
            ].sum()

            st.markdown(
                '<div class="section-heading">Transaction Amount Analysis</div>',
                unsafe_allow_html=True
            )

            amount_col1, amount_col2 = st.columns(2)

            with amount_col1:
                st.metric(
                    "Total Fraud Amount",
                    f"{fraud_amount:,.2f}"
                )

            with amount_col2:
                st.metric(
                    "Total Genuine Amount",
                    f"{genuine_amount:,.2f}"
                )

            amount_chart = pd.DataFrame({
                "Transaction Type": ["Fraud", "Genuine"],
                "Amount": [fraud_amount, genuine_amount]
            })

            fig = px.bar(
                amount_chart,
                x="Transaction Type",
                y="Amount",
                color="Transaction Type",
                title="Fraud vs Genuine Transaction Amount",
                color_discrete_map={
                    "Fraud": "#ef4444",
                    "Genuine": "#3F49D8"
                }
            )
            fig.update_layout(
                paper_bgcolor="white",
                plot_bgcolor="white",
                font_color="#080809",
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)

        # ------------------------------------------
        # RECENT FRAUD ALERTS
        # ------------------------------------------

        st.markdown(
            '<div class="section-heading">Recent Fraud Alerts</div>',
            unsafe_allow_html=True
        )

        fraud_records = df[df["prediction"] == 1].head(10)

        if fraud_records.empty:
            st.success("No fraud predictions found in the current records.")
        else:
            display_columns = [
                col for col in [
                    "transaction_id", "id", "amount",
                    "risk_score", "prediction"
                ]
                if col in fraud_records.columns
            ]

            st.dataframe(
                fraud_records[display_columns],
                use_container_width=True,
                hide_index=True
            )

        # ------------------------------------------
        # RECENT TRANSACTIONS
        # ------------------------------------------

        st.markdown(
            '<div class="section-heading">Recent Transactions</div>',
            unsafe_allow_html=True
        )

        st.dataframe(
            df.head(20),
            use_container_width=True,
            hide_index=True
        )



# --------------------------------------------------
# PAGE 2: SINGLE TRANSACTION
# --------------------------------------------------

elif page == "Single Transaction":

    st.title("🔍 Single Transaction Prediction")
    st.write("Enter transaction details or select a sample transaction.")

    sample_path = REPORTS_DIR / "dashboard_sample.csv"

    sample_df = (
        pd.read_csv(sample_path)
        if sample_path.exists() else pd.DataFrame()
    )

    transaction = None

    method = st.radio(
        "Choose input method",
        ["Use Sample Transaction", "Enter Manually"],
        horizontal=True
    )

    if method == "Use Sample Transaction":

        if sample_df.empty:
            st.warning("Sample transaction file not found.")
        else:
            available_rows = min(len(sample_df), 100)

            selected = st.selectbox(
                "Select sample transaction",
                range(available_rows),
                format_func=lambda x: f"Sample Transaction {x + 1}"
            )

            row = sample_df.iloc[selected]

            try:
                transaction = get_feature_values(row)
                st.success("Sample transaction loaded.")
                st.dataframe(
                    pd.DataFrame([transaction]),
                    use_container_width=True
                )
            except Exception as error:
                st.error(f"Could not load sample: {error}")

    else:

        with st.form("manual_transaction_form"):

            st.subheader("Transaction Details")

            amount = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=100.0
            )

            time_value = st.number_input(
                "Transaction Time",
                min_value=0.0,
                value=1000.0
            )

            st.caption("Enter anonymized V1–V28 feature values.")

            feature_values = {}

            columns = st.columns(3)

            for i in range(1, 29):
                feature = f"V{i}"
                with columns[(i - 1) % 3]:
                    feature_values[feature] = st.number_input(
                        feature,
                        value=0.0,
                        format="%.6f",
                        key=f"manual_{feature}"
                    )

            submitted = st.form_submit_button(
                "Load Transaction Details",
                use_container_width=True
            )

            if submitted:
                transaction = {
                    "Time": time_value,
                    "Amount": amount,
                    **feature_values
                }
                st.session_state["manual_transaction"] = transaction

        if "manual_transaction" in st.session_state:
            transaction = st.session_state["manual_transaction"]

    if transaction is not None:

        if st.button("🚀 Run Fraud Prediction", type="primary"):

            try:
                result = engine.predict(transaction, save=True)

                st.session_state["last_result"] = result
                st.session_state["last_transaction"] = transaction

                st.success("Prediction completed successfully.")

            except Exception as error:
                st.error(f"Prediction error: {error}")

    if "last_result" in st.session_state:
        st.divider()
        st.subheader("Latest Prediction Result")
        show_risk(st.session_state["last_result"])

        st.write(
            "Transaction Reference: "
            + str(st.session_state["last_result"]["transaction_ref"])
        )

        if st.button("Explain This Prediction with SHAP"):
            st.session_state["show_shap"] = True

        if st.session_state.get("show_shap", False):
            show_shap_explanation(
                st.session_state["last_transaction"]
            )


# --------------------------------------------------
# PAGE 3: BATCH ANALYSIS
# --------------------------------------------------

elif page == "Batch Analysis":

    st.title("📁 Batch Fraud Analysis")
    st.write("Upload a CSV file containing transaction features.")

    st.info(
        "Your CSV must contain Time, Amount, and V1 through V28. "
        "A Class column, if present, is not used for prediction."
    )

    uploaded_file = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            batch_df = pd.read_csv(uploaded_file)

            st.write("Uploaded dataset preview")
            st.dataframe(batch_df.head(10), use_container_width=True)

            missing = [
                feature for feature in engine.features
                if feature not in batch_df.columns
            ]

            if missing:
                st.error("Missing required columns: " + ", ".join(missing))

            else:
                if len(batch_df) > 10000:
                    st.warning(
                        "Only the first 10,000 rows will be processed."
                    )

                if st.button("Run Batch Fraud Analysis", type="primary"):

                    output = []
                    progress = st.progress(0)

                    records = batch_df.head(10000)

                    for index, (_, row) in enumerate(records.iterrows()):

                        try:
                            transaction = get_feature_values(row)
                            result = engine.predict(
                                transaction,
                                save=True
                            )

                            output.append(result)

                        except Exception as error:
                            output.append({
                                "row": index + 1,
                                "error": str(error)
                            })

                        progress.progress(
                            (index + 1) / len(records)
                        )

                    results_df = pd.DataFrame(output)

                    st.session_state["batch_results"] = results_df

                    st.success("Batch analysis completed.")

        except Exception as error:
            st.error(f"CSV processing error: {error}")

    if "batch_results" in st.session_state:

        results_df = st.session_state["batch_results"]

        st.subheader("Batch Prediction Results")
        st.dataframe(results_df, use_container_width=True)

        if "prediction" in results_df.columns:
            frauds = int(
                (results_df["prediction"] == 1).sum()
            )
            genuine = int(
                (results_df["prediction"] == 0).sum()
            )

            c1, c2 = st.columns(2)
            c1.metric("Fraud Predictions", frauds)
            c2.metric("Genuine Predictions", genuine)

        st.download_button(
            "Download Batch Results",
            data=results_df.to_csv(index=False).encode("utf-8"),
            file_name="batch_fraud_results.csv",
            mime="text/csv"
        )


# --------------------------------------------------
# PAGE 4: TRANSACTION INVESTIGATION
# --------------------------------------------------

elif page == "Transaction Investigation":

    st.title("🕵️ Transaction Investigation")

    df = get_transactions()

    if df.empty:
        st.info("No transaction records available.")
    else:

        search_text = st.text_input(
            "Search by transaction reference"
        )

        if search_text and "transaction_ref" in df.columns:
            df = df[
                df["transaction_ref"].astype(str).str.contains(
                    search_text,
                    case=False,
                    na=False
                )
            ]

        if "prediction" in df.columns:
            prediction_filter = st.selectbox(
                "Filter prediction",
                ["All", "Fraud", "Genuine"]
            )

            if prediction_filter == "Fraud":
                df = df[df["prediction"] == 1]
            elif prediction_filter == "Genuine":
                df = df[df["prediction"] == 0]

        st.dataframe(df, use_container_width=True)

        if not df.empty and "id" in df.columns:

            selected_id = st.selectbox(
                "Select transaction ID",
                df["id"].tolist()
            )

            selected_row = df[df["id"] == selected_id].iloc[0]

            st.subheader("Selected Transaction")
            st.json(selected_row.to_dict())

            if st.button("Create Investigation Case"):

                try:
                    case_ref = database.create_case(
                        transaction_id=int(selected_id),
                        priority="High",
                        notes="Created from Transaction Investigation page."
                    )

                    st.success(
                        f"Investigation case created: {case_ref}"
                    )

                except Exception as error:
                    st.error(f"Could not create case: {error}")


# --------------------------------------------------
# PAGE 5: CASE MANAGEMENT
# --------------------------------------------------

elif page == "Case Management":

    st.title("📋 Investigation Case Management")

    try:
        cases_df = to_dataframe(database.get_cases())
    except Exception as error:
        cases_df = pd.DataFrame()
        st.error(f"Could not load cases: {error}")

    if cases_df.empty:
        st.info("No investigation cases found.")
    else:

        st.dataframe(cases_df, use_container_width=True)

        if "id" in cases_df.columns:

            case_id = st.selectbox(
                "Select case",
                cases_df["id"].tolist()
            )

            new_status = st.selectbox(
                "Update case status",
                [
                    "Open",
                    "Under Investigation",
                    "Resolved",
                    "Closed"
                ]
            )

            notes = st.text_area("Investigation notes")

            if st.button("Update Case Status"):

                try:
                    database.update_case_status(
                        case_id,
                        new_status,
                        notes
                    )

                    st.success("Case status updated.")
                    st.rerun()

                except Exception as error:
                    st.error(f"Update failed: {error}")


# --------------------------------------------------
# PAGE 6: EXPLAINABLE AI
# --------------------------------------------------

elif page == "Explainable AI":

    st.title("🧠 Explainable AI – SHAP")
    st.write(
        "Understand which transaction features influenced the model's "
        "fraud prediction."
    )

    st.info(
        "SHAP values explain the model output. They do not prove that "
        "a transaction is actually fraudulent."
    )

    if "last_transaction" in st.session_state:

        if st.button("Explain Latest Transaction", type="primary"):
            st.session_state["run_shap_page"] = True

        if st.session_state.get("run_shap_page", False):
            show_shap_explanation(
                st.session_state["last_transaction"]
            )

    else:
        st.warning(
            "First go to Single Transaction and run a prediction. "
            "Then return here to explain it."
        )


# --------------------------------------------------
# PAGE 7: MODEL INTELLIGENCE
# --------------------------------------------------

elif page == "Model Intelligence":

    st.title("🤖 Model Intelligence")

    metrics = load_json(REPORTS_DIR / "metrics.json")
    model_info = load_json(MODELS_DIR / "model_info.json")

    st.subheader("Selected Model")
    st.write(
        model_info.get("model_name", engine.model_name)
    )

    st.write(
        "Model threshold: "
        + str(model_info.get("threshold", engine.threshold))
    )

    if metrics:

        st.subheader("Model Evaluation Metrics")

        metric_values = {}

        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                metric_values[key] = value

        if metric_values:

            cols = st.columns(min(4, len(metric_values)))

            for index, (name, value) in enumerate(metric_values.items()):
                with cols[index % len(cols)]:
                    st.markdown(
                        f"""
                        <div style="
                            background-color: #f1f5f9;
                            padding: 18px;
                            border-radius: 12px;
                            border: 1px solid #cbd5e1;
                            margin-bottom: 12px;
                        ">
                            <div style="
                                color: #334155;
                                font-size: 14px;
                                font-weight: 600;
                            ">{name.replace('_', ' ').title()}</div>
                            <div style="
                                color: #0f172a;
                                font-size: 28px;
                                font-weight: 700;
                            ">{value:.4f}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

        if "confusion_matrix" in metrics:

            cm = metrics["confusion_matrix"]

            if (
                isinstance(cm, list)
                and len(cm) == 2
                and len(cm[0]) == 2
            ):

                fig = px.imshow(
                    cm,
                    text_auto=True,
                    labels={
                        "x": "Predicted",
                        "y": "Actual",
                        "color": "Count"
                    },
                    x=["Genuine", "Fraud"],
                    y=["Genuine", "Fraud"],
                    title="Confusion Matrix"
                )

                st.plotly_chart(fig, use_container_width=True)

    comparison_path = REPORTS_DIR / "model_comparison.csv"

    if comparison_path.exists():

        comparison_df = pd.read_csv(comparison_path)

        st.subheader("Model Comparison")
        st.dataframe(comparison_df, use_container_width=True)

        numeric_columns = comparison_df.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numeric_columns:

            selected_metric = st.selectbox(
                "Select comparison metric",
                numeric_columns
            )

            name_column = (
                "Model"
                if "Model" in comparison_df.columns
                else comparison_df.columns[0]
            )

            fig = px.bar(
                comparison_df,
                x=name_column,
                y=selected_metric,
                title=f"Model Comparison – {selected_metric}"
            )

            st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Change Prediction Threshold")

    new_threshold = st.slider(
        "Fraud decision threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(engine.threshold),
        step=0.05
    )

    if st.button("Apply Threshold"):
        engine.set_threshold(new_threshold)
        st.success(
            f"New threshold applied: {engine.threshold:.2f}"
        )

    if st.button("Reset Threshold"):
        engine.reset_threshold()
        st.success("Default threshold restored.")
        st.rerun()


# --------------------------------------------------
# PAGE 8: AUDIT AND REPORTS
# --------------------------------------------------

elif page == "Audit & Reports":

    st.title("📑 Audit Logs & Reports")

    st.subheader("Audit Logs")

    try:
        logs_df = to_dataframe(
            database.get_audit_logs(limit=500)
        )

        if logs_df.empty:
            st.info("No audit logs available.")
        else:
            st.dataframe(logs_df, use_container_width=True)

            st.download_button(
                "Download Audit Logs CSV",
                data=logs_df.to_csv(index=False).encode("utf-8"),
                file_name="audit_logs.csv",
                mime="text/csv"
            )

    except Exception as error:
        st.warning(f"Could not load audit logs: {error}")

    st.divider()
    st.subheader("Transaction Reports")

    transactions_df = get_transactions()

    if transactions_df.empty:
        st.info("No transactions available for reporting.")
    else:

        st.dataframe(
            transactions_df.head(100),
            use_container_width=True
        )

        st.download_button(
            "Download Transaction Report CSV",
            data=transactions_df.to_csv(index=False).encode("utf-8"),
            file_name="fraud_transaction_report.csv",
            mime="text/csv"
        )

    st.divider()
    st.subheader("Model Metrics Report")

    metrics_path = REPORTS_DIR / "metrics.json"

    if metrics_path.exists():

        metrics_data = metrics_path.read_text(
            encoding="utf-8"
        )

        st.download_button(
            "Download Model Metrics JSON",
            data=metrics_data,
            file_name="model_metrics.json",
            mime="application/json"
        )

    else:
        st.info("Model metrics report not found.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.caption("Fraud Intelligence Platform")
st.sidebar.caption("Educational AI/ML Prototype")