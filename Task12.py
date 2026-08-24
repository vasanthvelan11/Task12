
from pathlib import Path
from datetime import date, timedelta
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st



st.set_page_config(
    page_title="Executive Sales Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path("data")
DATA_FILE = DATA_DIR / "executive_sales.csv"

RANDOM_SEED = 42



def generate_dataset(path=DATA_FILE, n_rows=75000):
    """
    Creates a realistic synthetic transactional sales dataset.

    The dataset is intentionally large enough to demonstrate:
    - aggregation
    - filtering
    - time-series analysis
    - segmentation
    - drill-down
    - validation
    """

    rng = np.random.default_rng(RANDOM_SEED)

    start_date = pd.Timestamp("2025-01-01")
    end_date = pd.Timestamp("2026-08-23")

    dates = pd.date_range(start_date, end_date, freq="D")

    regions = {
        "North": 0.20,
        "South": 0.19,
        "East": 0.22,
        "West": 0.24,
        "Central": 0.15,
    }

    segments = {
        "Enterprise": 0.30,
        "Mid-Market": 0.35,
        "SMB": 0.35,
    }

    categories = {
        "Technology": 0.30,
        "Professional Services": 0.24,
        "Hardware": 0.22,
        "Subscriptions": 0.24,
    }

    channels = {
        "Direct": 0.42,
        "Partner": 0.28,
        "Online": 0.20,
        "Retail": 0.10,
    }

    region_values = rng.choice(
        list(regions.keys()),
        size=n_rows,
        p=list(regions.values()),
    )

    segment_values = rng.choice(
        list(segments.keys()),
        size=n_rows,
        p=list(segments.values()),
    )

    category_values = rng.choice(
        list(categories.keys()),
        size=n_rows,
        p=list(categories.values()),
    )

    channel_values = rng.choice(
        list(channels.keys()),
        size=n_rows,
        p=list(channels.values()),
    )

    transaction_dates = pd.to_datetime(
        rng.choice(dates, size=n_rows)
    )


    products = {
        "Technology": [
            "Analytics Platform",
            "Cloud Infrastructure",
            "Security Suite",
            "Data Platform",
        ],
        "Professional Services": [
            "Implementation",
            "Consulting",
            "Training",
            "Support Services",
        ],
        "Hardware": [
            "Enterprise Device",
            "Network Equipment",
            "Server Hardware",
            "Storage System",
        ],
        "Subscriptions": [
            "Basic Subscription",
            "Professional Subscription",
            "Enterprise Subscription",
            "Premium Subscription",
        ],
    }

    product_values = [
        rng.choice(products[c])
        for c in category_values
    ]


    customer_ids = [
        f"CUST-{x:05d}"
        for x in rng.integers(1, 12001, size=n_rows)
    ]


    order_ids = [
        f"ORD-{x:07d}"
        for x in range(1, n_rows + 1)
    ]


    base_prices = {
        "Technology": 1450,
        "Professional Services": 2200,
        "Hardware": 1750,
        "Subscriptions": 850,
    }

    price = np.array([
        base_prices[c] for c in category_values
    ])


    segment_multiplier = np.array([
        {
            "Enterprise": 2.4,
            "Mid-Market": 1.4,
            "SMB": 0.75,
        }[s]
        for s in segment_values
    ])

    region_multiplier = np.array([
        {
            "North": 1.00,
            "South": 0.92,
            "East": 1.08,
            "West": 1.14,
            "Central": 0.97,
        }[r]
        for r in region_values
    ])


    channel_multiplier = np.array([
        {
            "Direct": 1.10,
            "Partner": 0.96,
            "Online": 0.90,
            "Retail": 0.88,
        }[c]
        for c in channel_values
    ])

    units = rng.integers(1, 8, size=n_rows)

    month = transaction_dates.month.values

    seasonality = np.where(
        np.isin(month, [11, 12]), 1.18,
        np.where(np.isin(month, [1, 2]), 0.91, 1.0)
    )

    revenue = (
        price
        * segment_multiplier
        * region_multiplier
        * channel_multiplier
        * units
        * seasonality
        * rng.normal(1.0, 0.12, n_rows)
    )

    revenue = np.maximum(revenue, 100).round(2)

    margin_base = np.array([
        {
            "Technology": 0.43,
            "Professional Services": 0.31,
            "Hardware": 0.24,
            "Subscriptions": 0.68,
        }[c]
        for c in category_values
    ])

    margin_noise = rng.normal(0, 0.035, n_rows)
    gross_margin = np.clip(
        margin_base + margin_noise,
        0.10,
        0.80,
    )

    gross_profit = (revenue * gross_margin).round(2)

    discount = np.clip(
        rng.normal(0.075, 0.035, n_rows),
        0,
        0.30,
    ).round(4)

    sales_rep = [
        f"Rep-{x:03d}"
        for x in rng.integers(1, 151, size=n_rows)
    ]

    customer_type = np.where(
        segment_values == "Enterprise",
        "Strategic",
        np.where(
            segment_values == "Mid-Market",
            "Growth",
            "Standard",
        ),
    )

    df = pd.DataFrame({
        "order_id": order_ids,
        "order_date": transaction_dates,
        "customer_id": customer_ids,
        "region": region_values,
        "segment": segment_values,
        "category": category_values,
        "product": product_values,
        "channel": channel_values,
        "customer_type": customer_type,
        "sales_rep": sales_rep,
        "units": units,
        "revenue": revenue,
        "gross_profit": gross_profit,
        "gross_margin": gross_margin,
        "discount_pct": discount,
    })

    df["month"] = df["order_date"].dt.to_period("M").astype(str)
    df["year"] = df["order_date"].dt.year
    df["quarter"] = df["order_date"].dt.to_period("Q").astype(str)

    # Sort for easier inspection
    df = df.sort_values("order_date").reset_index(drop=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

    return df



@st.cache_data
def load_data():
    """
    Single source of truth:
    all dashboard calculations originate from this dataframe.
    """

    if not DATA_FILE.exists():
        df = generate_dataset()
    else:
        df = pd.read_csv(DATA_FILE)

    df["order_date"] = pd.to_datetime(df["order_date"])

    return df



def validate_data(df):
    """
    Returns validation results for executive dashboard use.
    """

    required_columns = [
        "order_id",
        "order_date",
        "customer_id",
        "region",
        "segment",
        "category",
        "product",
        "channel",
        "sales_rep",
        "units",
        "revenue",
        "gross_profit",
        "gross_margin",
    ]

    missing_columns = [
        c for c in required_columns
        if c not in df.columns
    ]

    checks = {}

    checks["Required columns"] = len(missing_columns) == 0
    checks["No duplicate orders"] = (
        df["order_id"].duplicated().sum() == 0
        if "order_id" in df.columns
        else False
    )
    checks["No negative revenue"] = (
        df["revenue"].ge(0).all()
        if "revenue" in df.columns
        else False
    )
    checks["No negative units"] = (
        df["units"].ge(0).all()
        if "units" in df.columns
        else False
    )
    checks["Valid dates"] = (
        df["order_date"].notna().all()
        if "order_date" in df.columns
        else False
    )
    checks["Valid gross margin"] = (
        df["gross_margin"].between(0, 1).all()
        if "gross_margin" in df.columns
        else False
    )

    return checks, missing_columns



def calculate_metrics(df):
    """
    Central metric dictionary.

    This prevents different dashboard tiles from using
    different definitions of the same KPI.
    """

    revenue = df["revenue"].sum()
    gross_profit = df["gross_profit"].sum()
    orders = df["order_id"].nunique()
    units = df["units"].sum()

    gross_margin = (
        gross_profit / revenue
        if revenue != 0
        else 0
    )

    aov = (
        revenue / orders
        if orders != 0
        else 0
    )

    customers = df["customer_id"].nunique()

    return {
        "revenue": revenue,
        "gross_profit": gross_profit,
        "gross_margin": gross_margin,
        "orders": orders,
        "units": units,
        "aov": aov,
        "customers": customers,
    }


def format_currency(value):
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:.1f}K"
    return f"${value:,.0f}"


def format_number(value):
    return f"{value:,.0f}"



try:
    df = load_data()

except Exception as e:
    st.error("Unable to load the dashboard dataset.")
    st.exception(e)
    st.stop()



validation_results, missing_columns = validate_data(df)

if missing_columns:
    st.error(
        "Dataset is missing required columns: "
        + ", ".join(missing_columns)
    )
    st.stop()



st.title("📊 Executive Sales Dashboard")

st.caption(
    "Decision-grade executive view | "
    "Revenue, profitability, customers, products and channels"
)



st.sidebar.header("Dashboard Filters")

min_date = df["order_date"].min().date()
max_date = df["order_date"].max().date()

date_range = st.sidebar.date_input(
    "Date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

regions_filter = st.sidebar.multiselect(
    "Region",
    options=sorted(df["region"].unique()),
    default=sorted(df["region"].unique()),
)

segments_filter = st.sidebar.multiselect(
    "Customer segment",
    options=sorted(df["segment"].unique()),
    default=sorted(df["segment"].unique()),
)

categories_filter = st.sidebar.multiselect(
    "Product category",
    options=sorted(df["category"].unique()),
    default=sorted(df["category"].unique()),
)

channels_filter = st.sidebar.multiselect(
    "Channel",
    options=sorted(df["channel"].unique()),
    default=sorted(df["channel"].unique()),
)



if len(date_range) != 2:
    st.warning("Please select both a start and end date.")
    st.stop()

start_date, end_date = date_range

filtered_df = df[
    (df["order_date"].dt.date >= start_date)
    & (df["order_date"].dt.date <= end_date)
    & (df["region"].isin(regions_filter))
    & (df["segment"].isin(segments_filter))
    & (df["category"].isin(categories_filter))
    & (df["channel"].isin(channels_filter))
].copy()


if filtered_df.empty:
    st.warning(
        "No data matches the selected filters. "
        "Try widening the date range or removing a filter."
    )
    st.stop()



latest_data_date = df["order_date"].max().date()
data_age = (date.today() - latest_data_date).days


if data_age <= 1:
    freshness_status = "🟢 Fresh"
elif data_age <= 7:
    freshness_status = "🟡 Recent"
else:
    freshness_status = "🔴 Stale"



info_col1, info_col2, info_col3 = st.columns(3)

with info_col1:
    st.info(
        f"**Data freshness:** {freshness_status}\n\n"
        f"Latest transaction: **{latest_data_date}**"
    )

with info_col2:
    st.info(
        f"**Rows available:** {len(df):,}\n\n"
        f"Rows selected: **{len(filtered_df):,}**"
    )

with info_col3:
    validation_passed = all(validation_results.values())

    status = "PASS" if validation_passed else "CHECK"

    st.info(
        f"**Data validation:** {status}\n\n"
        f"{sum(validation_results.values())}/"
        f"{len(validation_results)} checks passed"
    )



metrics = calculate_metrics(filtered_df)

st.subheader("Executive Summary")

kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)

with kpi1:
    st.metric(
        "Revenue",
        format_currency(metrics["revenue"]),
    )

with kpi2:
    st.metric(
        "Gross Profit",
        format_currency(metrics["gross_profit"]),
    )

with kpi3:
    st.metric(
        "Gross Margin",
        f"{metrics['gross_margin']:.1%}",
    )

with kpi4:
    st.metric(
        "Orders",
        format_number(metrics["orders"]),
    )

with kpi5:
    st.metric(
        "Customers",
        format_number(metrics["customers"]),
    )

with kpi6:
    st.metric(
        "Avg Order Value",
        format_currency(metrics["aov"]),
    )


with st.expander("Metric definitions"):
    st.markdown(
        """
        **Revenue**  
        Sum of transaction revenue.

        **Gross Profit**  
        Revenue minus direct cost of goods/services.

        **Gross Margin**  
        Gross Profit ÷ Revenue.

        **Orders**  
        Count of unique order IDs.

        **Customers**  
        Count of unique customer IDs.

        **Average Order Value**  
        Revenue ÷ unique orders.

        **Freshness**  
        Number of days between today and the latest transaction date.

        **Single source of truth**  
        All dashboard KPIs are calculated from the same validated
        transaction-level dataset.
        """
    )



st.subheader("1. Revenue Trend")

daily = (
    filtered_df
    .groupby("order_date", as_index=False)
    .agg(
        revenue=("revenue", "sum"),
        gross_profit=("gross_profit", "sum"),
        orders=("order_id", "nunique"),
    )
)

fig_trend = px.line(
    daily,
    x="order_date",
    y="revenue",
    markers=False,
    title="Daily Revenue",
    labels={
        "order_date": "Date",
        "revenue": "Revenue",
    },
)

fig_trend.update_layout(
    hovermode="x unified",
    height=400,
)

st.plotly_chart(
    fig_trend,
    use_container_width=True,
)



col_left, col_right = st.columns(2)

with col_left:

    st.subheader("2. Revenue by Region")

    region_summary = (
        filtered_df
        .groupby("region", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            gross_profit=("gross_profit", "sum"),
            orders=("order_id", "nunique"),
        )
        .sort_values("revenue", ascending=False)
    )

    region_summary["margin"] = (
        region_summary["gross_profit"]
        / region_summary["revenue"]
    )

    fig_region = px.bar(
        region_summary,
        x="region",
        y="revenue",
        color="region",
        text_auto=".2s",
        title="Revenue by Region",
    )

    st.plotly_chart(
        fig_region,
        use_container_width=True,
    )


with col_right:

    st.subheader("3. Revenue by Segment")

    segment_summary = (
        filtered_df
        .groupby("segment", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            gross_profit=("gross_profit", "sum"),
            orders=("order_id", "nunique"),
        )
    )

    segment_summary["margin"] = (
        segment_summary["gross_profit"]
        / segment_summary["revenue"]
    )

    fig_segment = px.bar(
        segment_summary,
        x="segment",
        y="revenue",
        color="segment",
        text_auto=".2s",
        title="Revenue by Customer Segment",
    )

    st.plotly_chart(
        fig_segment,
        use_container_width=True,
    )



col_left, col_right = st.columns(2)

with col_left:

    st.subheader("4. Product Category Performance")

    category_summary = (
        filtered_df
        .groupby("category", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            gross_profit=("gross_profit", "sum"),
            units=("units", "sum"),
        )
    )

    category_summary["gross_margin"] = (
        category_summary["gross_profit"]
        / category_summary["revenue"]
    )

    fig_category = px.bar(
        category_summary.sort_values(
            "revenue",
            ascending=False,
        ),
        x="revenue",
        y="category",
        orientation="h",
        color="gross_margin",
        color_continuous_scale="Blues",
        title="Revenue and Margin by Category",
    )

    st.plotly_chart(
        fig_category,
        use_container_width=True,
    )


with col_right:

    st.subheader("5. Channel Performance")

    channel_summary = (
        filtered_df
        .groupby("channel", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            gross_profit=("gross_profit", "sum"),
            orders=("order_id", "nunique"),
        )
    )

    channel_summary["gross_margin"] = (
        channel_summary["gross_profit"]
        / channel_summary["revenue"]
    )

    fig_channel = px.scatter(
        channel_summary,
        x="orders",
        y="revenue",
        size="gross_profit",
        color="gross_margin",
        hover_name="channel",
        color_continuous_scale="Viridis",
        title="Channel: Orders vs Revenue",
    )

    st.plotly_chart(
        fig_channel,
        use_container_width=True,
    )



st.subheader("6. Top Products")

product_summary = (
    filtered_df
    .groupby("product", as_index=False)
    .agg(
        revenue=("revenue", "sum"),
        gross_profit=("gross_profit", "sum"),
        units=("units", "sum"),
        orders=("order_id", "nunique"),
    )
)

product_summary["gross_margin"] = (
    product_summary["gross_profit"]
    / product_summary["revenue"]
)

product_summary = product_summary.sort_values(
    "revenue",
    ascending=False,
)

st.dataframe(
    product_summary.style.format({
        "revenue": "${:,.0f}",
        "gross_profit": "${:,.0f}",
        "gross_margin": "{:.1%}",
        "units": "{:,.0f}",
        "orders": "{:,.0f}",
    }),
    use_container_width=True,
    hide_index=True,
)



st.subheader("7. Drill-down")

drill_dimension = st.selectbox(
    "Choose a dimension",
    [
        "region",
        "segment",
        "category",
        "product",
        "channel",
        "sales_rep",
    ],
)

drill_summary = (
    filtered_df
    .groupby(drill_dimension, as_index=False)
    .agg(
        revenue=("revenue", "sum"),
        gross_profit=("gross_profit", "sum"),
        orders=("order_id", "nunique"),
        customers=("customer_id", "nunique"),
        units=("units", "sum"),
    )
)

drill_summary["gross_margin"] = (
    drill_summary["gross_profit"]
    / drill_summary["revenue"]
)

drill_summary["aov"] = (
    drill_summary["revenue"]
    / drill_summary["orders"]
)

drill_summary = drill_summary.sort_values(
    "revenue",
    ascending=False,
)

st.dataframe(
    drill_summary.style.format({
        "revenue": "${:,.0f}",
        "gross_profit": "${:,.0f}",
        "gross_margin": "{:.1%}",
        "aov": "${:,.0f}",
        "orders": "{:,.0f}",
        "customers": "{:,.0f}",
        "units": "{:,.0f}",
    }),
    use_container_width=True,
    hide_index=True,
)



st.subheader("8. Executive Questions")

top_region = (
    filtered_df.groupby("region")["revenue"]
    .sum()
    .idxmax()
)

top_category = (
    filtered_df.groupby("category")["revenue"]
    .sum()
    .idxmax()
)

top_channel = (
    filtered_df.groupby("channel")["revenue"]
    .sum()
    .idxmax()
)

best_margin_category = (
    filtered_df.groupby("category")
    .apply(
        lambda x: x["gross_profit"].sum()
        / x["revenue"].sum()
    )
    .idxmax()
)

q1, q2 = st.columns(2)

with q1:
    st.markdown(
        f"""
        ### What is driving revenue?

        - **Top region:** {top_region}
        - **Top product category:** {top_category}
        - **Top channel:** {top_channel}
        """
    )

with q2:
    st.markdown(
        f"""
        ### Where is profitability strongest?

        - **Highest-margin category:** {best_margin_category}
        - **Overall gross margin:** {metrics["gross_margin"]:.1%}
        - **Average order value:** {format_currency(metrics["aov"])}
        """
    )



st.subheader("9. Data Quality & Verification")

quality_rows = []

for check_name, passed in validation_results.items():
    quality_rows.append({
        "Check": check_name,
        "Status": "PASS" if passed else "FAIL",
    })

quality_df = pd.DataFrame(quality_rows)

st.dataframe(
    quality_df,
    use_container_width=True,
    hide_index=True,
)

with st.expander("Validation details"):

    st.write(
        f"Dataset contains **{len(df):,} transaction rows**."
    )

    st.write(
        f"Date range: **{df['order_date'].min().date()}** "
        f"to **{df['order_date'].max().date()}**"
    )

    st.write(
        f"Unique customers: **{df['customer_id'].nunique():,}**"
    )

    st.write(
        f"Unique orders: **{df['order_id'].nunique():,}**"
    )

    st.write(
        f"Total revenue: **{format_currency(df['revenue'].sum())}**"
    )



with st.expander("View transaction-level data"):

    st.dataframe(
        filtered_df.head(1000),
        use_container_width=True,
        hide_index=True,
    )



st.download_button(
    label="⬇️ Download filtered data as CSV",
    data=filtered_df.to_csv(index=False).encode("utf-8"),
    file_name="executive_dashboard_filtered.csv",
    mime="text/csv",
)


st.divider()

st.caption(
    "Executive Dashboard | Single source of truth | "
    "Metrics validated before presentation | "
    "Synthetic industry-immersion dataset"
)
