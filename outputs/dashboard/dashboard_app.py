"""Streamlit dashboard with filters.  Run from the project root:
    streamlit run outputs/dashboard/dashboard_app.py"""
import streamlit as st
from dashboard_core import figure, kpis, load

st.set_page_config(page_title="E-Commerce Sales Dashboard", layout="wide")
st.title("E-Commerce Sales Dashboard | 2025")
st.caption("Completed (delivered) orders only · synthetic dataset")
df = load()

with st.sidebar:
    st.header("Filters")
    months = st.multiselect("Month", sorted(df.order_month.unique()), default=[])
    cats = st.multiselect("Category", sorted(df.category.unique()), default=[])
    regions = st.multiselect("Region", sorted(df.region.unique()), default=[])
    pays = st.multiselect("Payment mode", sorted(df.payment_mode.unique()), default=[])
for col, chosen in [("order_month", months), ("category", cats), ("region", regions), ("payment_mode", pays)]:
    if chosen:
        df = df[df[col].isin(chosen)]

if df.empty:
    st.warning("No rows match these filters.")
else:
    cols = st.columns(6)
    for c, (k, v) in zip(cols, kpis(df).items()):
        c.metric(k, v)
    st.plotly_chart(figure(df), width="stretch")
