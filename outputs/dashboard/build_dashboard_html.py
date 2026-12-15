"""Creates dashboard_interactive.html: a single offline file with KPI cards and hoverable Plotly charts.
Run:  python outputs/dashboard/build_dashboard_html.py"""
from pathlib import Path

from dashboard_core import NAVY, TEAL, figure, kpis, load

df = load()
cards = "".join(f'<div class="card"><div class="l">{k}</div><div class="v">{v}</div></div>' for k, v in kpis(df).items())
chart = figure(df).to_html(full_html=False, include_plotlyjs=True, config={"displaylogo": False})
html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>E-Commerce Sales Dashboard 2025</title>
<style>body{{margin:0;background:#EEF1F6;font-family:'Segoe UI',Arial,sans-serif}}
header{{background:{NAVY};color:#fff;padding:16px 28px;display:flex;justify-content:space-between;align-items:center}}
header h1{{margin:0;font-size:24px}}header span{{font-size:13px;color:#C9D3E3}}
.cards{{display:flex;gap:14px;padding:18px 28px 0}}.card{{flex:1;background:#fff;border:1px solid #D5DBE5;padding:12px 16px}}
.l{{font-size:13px;color:#666}}.v{{font-size:26px;font-weight:700;color:{NAVY};margin-top:4px}}
.chart{{margin:18px 28px;background:#fff;border:1px solid #D5DBE5;padding:8px}}</style></head><body>
<header><h1>E-Commerce Sales Dashboard | 2025</h1><span>Completed (delivered) orders · synthetic dataset · built with Python and Plotly</span></header>
<div class="cards">{cards}</div><div class="chart">{chart}</div></body></html>"""
out = Path(__file__).with_name("dashboard_interactive.html")
out.write_text(html, encoding="utf-8")
print("saved", out, "|", kpis(df))
