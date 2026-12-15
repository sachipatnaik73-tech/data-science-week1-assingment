"""Shared dashboard logic: KPI calculation and Plotly figures (used by the HTML export and the Streamlit app).
Definitions match the notebook: revenue = Delivered orders only, AOV = revenue / completed orders."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "cleaned" / "ecommerce_orders_cleaned.csv"
NAVY, TEAL, ORANGE, GOLD, GREY = "#1F3A5F", "#2A9D8F", "#E76F51", "#E9C46A", "#8D99AE"
PALETTE = [NAVY, TEAL, ORANGE, GOLD, "#6A4C93", "#4CC9F0", GREY, "#9C6644"]


def load():
    return pd.read_csv(DATA, parse_dates=["order_date"])


def inr(x):
    return f"₹{x / 1e7:,.2f} Cr" if x >= 1e7 else f"₹{x / 1e5:,.2f} L" if x >= 1e5 else f"₹{x:,.0f}"


def kpis(df):
    done = df[df.delivery_status == "Delivered"]
    orders = df.groupby("order_id").delivery_status.first()
    per_cust = done.groupby("customer_id").order_id.nunique()
    rev = done.total_amount.sum()
    n_done = done.order_id.nunique()
    return {
        "Total Revenue": inr(rev), "Completed Orders": f"{n_done:,}",
        "Avg Order Value": f"₹{rev / n_done:,.0f}" if n_done else "-", "Units Sold": f"{int(done.quantity.sum()):,}",
        "Repeat Customers": f"{(per_cust >= 2).mean() * 100:.1f}%" if len(per_cust) else "-",
        "Cancellation Rate": f"{(orders == 'Cancelled').mean() * 100:.1f}%" if len(orders) else "-",
    }


def figure(df):
    done = df[df.delivery_status == "Delivered"]
    monthly = done.groupby("order_month").total_amount.sum() / 1e5
    cat = (done.groupby("category").total_amount.sum() / 1e5).sort_values()
    city = (done[done.city != "Unknown"].groupby("city").total_amount.sum() / 1e5).sort_values().tail(10)
    prod = (done.groupby("product_name").total_amount.sum() / 1e5).sort_values().tail(5)
    pay = df.groupby("order_id").agg(p=("payment_mode", "first")).p.value_counts()
    cust = done.groupby("customer_id").agg(o=("order_id", "nunique"), r=("total_amount", "sum"))
    rep = cust.o >= 2
    fig = make_subplots(
        rows=3, cols=3, specs=[[{"colspan": 2}, None, {"type": "domain"}], [{}, {}, {}], [{}, {}, {}]],
        subplot_titles=("Monthly revenue (₹ lakh)", "Orders by payment mode", "Revenue by category (₹ lakh)",
                        "Top 10 cities (₹ lakh)", "Top 5 products (₹ lakh)",
                        "Share of customers (%)", "Share of revenue (%)", "Revenue by region (₹ lakh)"),
        vertical_spacing=0.13, horizontal_spacing=0.1)
    fig.add_trace(go.Scatter(x=monthly.index, y=monthly.values, mode="lines+markers", line=dict(color=NAVY, width=3),
                             fill="tozeroy", fillcolor="rgba(42,157,143,0.15)", name="Revenue",
                             hovertemplate="%{x}<br>₹%{y:.1f} L<extra></extra>"), 1, 1)
    fig.add_trace(go.Pie(labels=pay.index, values=pay.values, hole=0.55, marker=dict(colors=PALETTE), textinfo="percent",
                         name="Payment"), 1, 3)
    fig.add_trace(go.Bar(x=cat.values, y=cat.index, orientation="h", marker_color=TEAL, name="Category",
                         hovertemplate="%{y}<br>₹%{x:.1f} L<extra></extra>"), 2, 1)
    fig.add_trace(go.Bar(x=city.values, y=city.index, orientation="h", marker_color=NAVY, name="City",
                         hovertemplate="%{y}<br>₹%{x:.1f} L<extra></extra>"), 2, 2)
    fig.add_trace(go.Bar(x=prod.values, y=prod.index, orientation="h", marker_color=ORANGE, name="Product",
                         hovertemplate="%{y}<br>₹%{x:.1f} L<extra></extra>"), 2, 3)
    if len(cust):
        fig.add_trace(go.Bar(x=["One-time", "Repeat"], y=[(~rep).mean() * 100, rep.mean() * 100], marker_color=[GREY, TEAL],
                             name="Customers %", hovertemplate="%{x}: %{y:.1f}%<extra></extra>"), 3, 1)
        fig.add_trace(go.Bar(x=["One-time", "Repeat"], y=[cust.r[~rep].sum() / cust.r.sum() * 100, cust.r[rep].sum() / cust.r.sum() * 100],
                             marker_color=[GREY, TEAL], name="Revenue %", hovertemplate="%{x}: %{y:.1f}%<extra></extra>"), 3, 2)
    reg = (done[done.region != "Unknown"].groupby("region").total_amount.sum() / 1e5).sort_values()
    fig.add_trace(go.Bar(x=reg.values, y=reg.index, orientation="h", marker_color=GOLD, name="Region",
                         hovertemplate="%{y}<br>₹%{x:.1f} L<extra></extra>"), 3, 3)
    fig.update_layout(height=980, showlegend=False, template="plotly_white", margin=dict(t=70, l=20, r=20, b=20),
                      font=dict(family="Segoe UI, Arial", size=12), plot_bgcolor="white")
    fig.update_yaxes(ticksuffix="%", row=3, col=1)
    fig.update_yaxes(ticksuffix="%", row=3, col=2)
    for a in fig.layout.annotations:
        a.font = dict(size=13, color=NAVY)
    return fig
