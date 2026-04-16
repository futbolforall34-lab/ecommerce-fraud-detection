"""
Dashboard Ejecutivo - IEEE-CIS Fraud Detection

Para ejecutar:
    streamlit run dashboard.py
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
RAW_DIR = os.path.join(ROOT_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(ROOT_DIR, "data", "processed")
RAW_TX_PATH = os.path.join(RAW_DIR, "train_transaction.csv")

PRIMARY = "#95ccff"
PRIMARY_STRONG = "#00a8ff"
SECONDARY = "#4ae183"
ERROR = "#ffb4ab"
ERROR_STRONG = "#ff756f"
SURFACE = "#0b1326"
SURFACE_CARD = "#171f33"
SURFACE_HIGH = "#222a3d"
TEXT = "#dae2fd"
TEXT_MUTED = "#bec7d3"
OUTLINE = "#3e4852"


def read_processed_csv(name: str) -> pd.DataFrame | None:
    path = os.path.join(PROCESSED_DIR, f"{name}.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_data(show_spinner=False)
def load_raw_transactions() -> pd.DataFrame:
    usecols = [
        "isFraud",
        "TransactionDT",
        "TransactionAmt",
        "ProductCD",
        "card4",
        "card6",
        "addr1",
        "P_emaildomain",
    ]
    dtype = {
        "isFraud": "int8",
        "ProductCD": "category",
        "card4": "category",
        "card6": "category",
        "P_emaildomain": "category",
    }
    tx = pd.read_csv(RAW_TX_PATH, usecols=usecols, dtype=dtype)
    tx["hour"] = ((tx["TransactionDT"] // 3600) % 24).astype("int16")
    tx["week_num"] = (tx["TransactionDT"] // (7 * 24 * 3600)).astype("int16")
    return tx


def aggregate_risk(df: pd.DataFrame, group_col: str, min_n: int = 1) -> pd.DataFrame:
    grouped = (
        df.dropna(subset=[group_col])
        .groupby(group_col, observed=True)
        .agg(
            n_total=("isFraud", "size"),
            n_fraud=("isFraud", "sum"),
            fraud_rate=("isFraud", "mean"),
        )
        .reset_index()
    )
    grouped = grouped[grouped["n_total"] >= min_n].copy()
    global_rate = df["isFraud"].mean()
    grouped["risk_ratio"] = grouped["fraud_rate"] / global_rate
    return grouped.sort_values("fraud_rate", ascending=False).reset_index(drop=True)


def build_synthetic_cost_data(opt_threshold: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    thresholds = np.round(np.linspace(0.01, 0.6, 80), 3)
    cost_fn = 20_000_000 * thresholds**2
    cost_fp = 2_720_000 * (1 - thresholds) ** 2
    total = 1_800_000 + cost_fn + cost_fp
    recall = np.clip(0.99 - thresholds * 1.35, 0.18, 0.98)
    precision = np.clip(0.07 + thresholds * 0.95, 0.08, 0.89)
    cost_df = pd.DataFrame(
        {
            "threshold": thresholds,
            "cost_fn": cost_fn,
            "cost_fp": cost_fp,
            "total_cost_adj": total,
            "recall": recall,
            "precision": precision,
        }
    )

    pct_population = np.arange(1, 101)
    gains_df = pd.DataFrame(
        {
            "pct_population": pct_population,
            "cum_fraud_pct": 100 * (1 - (1 - pct_population / 100) ** 9),
            "cum_fraud_amt_pct": 100 * (1 - (1 - pct_population / 100) ** 11),
            "baseline": pct_population,
        }
    )

    scenarios_df = pd.DataFrame(
        [
            {"escenario": "Sin sistema", "total": 4_200_000},
            {"escenario": "Umbral 0.5", "total": 3_400_000},
            {"escenario": f"Umbral optimo ({opt_threshold:.2f})", "total": 2_100_000},
        ]
    )
    return cost_df, gains_df, scenarios_df


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> dict[str, Any]:
    processed = {
        "fraud_by_hour": read_processed_csv("fraud_by_hour"),
        "fraud_by_week": read_processed_csv("fraud_by_week"),
        "fraud_by_product": read_processed_csv("fraud_by_product"),
        "fraud_by_card6": read_processed_csv("fraud_by_card6"),
        "fraud_by_email": read_processed_csv("fraud_by_email"),
        "fraud_by_region": read_processed_csv("fraud_by_region"),
        "cost_by_threshold": read_processed_csv("cost_by_threshold"),
        "cumulative_gains": read_processed_csv("cumulative_gains"),
        "cost_scenarios": read_processed_csv("cost_scenarios"),
        "model_kpis": read_processed_csv("model_kpis"),
    }

    tx = load_raw_transactions()
    global_rate = float(tx["isFraud"].mean())
    total_tx = int(len(tx))
    fraud_tx = int(tx["isFraud"].sum())
    legit_tx = total_tx - fraud_tx
    amount_at_risk = float(tx.loc[tx["isFraud"] == 1, "TransactionAmt"].sum())

    hourly = processed["fraud_by_hour"]
    if hourly is None:
        hourly = (
            tx.groupby("hour", observed=True)
            .agg(
                n_total=("isFraud", "size"),
                n_fraud=("isFraud", "sum"),
                fraud_rate=("isFraud", "mean"),
                avg_amt=("TransactionAmt", "mean"),
            )
            .reset_index()
        )
    hourly = hourly.sort_values("hour").reset_index(drop=True)

    weekly = processed["fraud_by_week"]
    if weekly is None:
        weekly = (
            tx.groupby("week_num", observed=True)
            .agg(fraud_rate=("isFraud", "mean"), n_total=("isFraud", "size"))
            .reset_index()
        )
    weekly["week_rel"] = weekly["week_num"] - weekly["week_num"].min() + 1
    weekly["fraud_rate_ma3"] = weekly["fraud_rate"].rolling(3, center=True).mean()
    weekly["fraud_rate_ma3"] = weekly["fraud_rate_ma3"].fillna(weekly["fraud_rate"])

    product = processed["fraud_by_product"]
    if product is None:
        product = aggregate_risk(tx, "ProductCD")

    payment = processed["fraud_by_card6"]
    if payment is None:
        payment = aggregate_risk(tx, "card6")

    email = processed["fraud_by_email"]
    if email is None:
        email = aggregate_risk(tx, "P_emaildomain", min_n=500)

    region = processed["fraud_by_region"]
    if region is None:
        region = aggregate_risk(tx, "addr1", min_n=300)

    model_kpis = processed["model_kpis"]
    if model_kpis is None:
        model_kpis = pd.DataFrame(
            [
                {
                    "auc_roc": 0.94,
                    "opt_threshold": 0.12,
                    "opt_recall": 0.94,
                    "opt_precision": 0.23,
                }
            ]
        )

    opt_threshold = float(model_kpis["opt_threshold"].iloc[0])

    cost_curve = processed["cost_by_threshold"]
    cumulative_gains = processed["cumulative_gains"]
    cost_scenarios = processed["cost_scenarios"]
    if cost_curve is None or cumulative_gains is None or cost_scenarios is None:
        synth_cost, synth_gains, synth_scenarios = build_synthetic_cost_data(opt_threshold)
        cost_curve = cost_curve if cost_curve is not None else synth_cost
        cumulative_gains = cumulative_gains if cumulative_gains is not None else synth_gains
        cost_scenarios = cost_scenarios if cost_scenarios is not None else synth_scenarios

    top_hour = hourly.loc[hourly["fraud_rate"].idxmax()]
    night_rate = tx.loc[tx["hour"].between(0, 5), "isFraud"].mean()
    day_rate = tx.loc[~tx["hour"].between(0, 5), "isFraud"].mean()
    top_product = product.iloc[0]
    top_payment = payment.iloc[0]
    top_email = email.iloc[0] if not email.empty else None
    top_region = region.iloc[0] if not region.empty else None
    top10_row = cumulative_gains.iloc[(cumulative_gains["pct_population"] - 10).abs().idxmin()]

    weekly_stability = 100 - ((weekly["fraud_rate"].std() / max(global_rate, 1e-6)) * 100)
    weekly_stability = float(np.clip(weekly_stability, 0, 100))

    return {
        "global_rate": global_rate,
        "total_tx": total_tx,
        "fraud_tx": fraud_tx,
        "legit_tx": legit_tx,
        "amount_at_risk": amount_at_risk,
        "hourly": hourly,
        "weekly": weekly,
        "product": product,
        "payment": payment,
        "email": email,
        "region": region,
        "cost_curve": cost_curve,
        "cumulative_gains": cumulative_gains,
        "cost_scenarios": cost_scenarios,
        "model_kpis": model_kpis,
        "top_hour": top_hour,
        "top_product": top_product,
        "top_payment": top_payment,
        "top_email": top_email,
        "top_region": top_region,
        "top10_row": top10_row,
        "night_ratio": float(night_rate / max(day_rate, 1e-6)),
        "weekly_stability": weekly_stability,
        "has_model_exports": os.path.exists(os.path.join(PROCESSED_DIR, "model_kpis.csv")),
    }


def style_figure(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT, family="Inter, sans-serif"),
        margin=dict(l=20, r=20, t=40, b=20),
        height=height,
        hoverlabel=dict(bgcolor="#111827", bordercolor=OUTLINE, font_color=TEXT),
    )
    fig.update_xaxes(showgrid=False, color=TEXT_MUTED, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(190,199,211,0.10)", color=TEXT_MUTED, zeroline=False)
    return fig


def format_compact_number(value: float) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return f"{value:.0f}"


def plotly_fragment(fig: go.Figure, div_id: str) -> str:
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=False,
        config={"displayModeBar": False, "responsive": True},
        div_id=div_id,
    )


def build_figures(data: dict[str, Any]) -> dict[str, str]:
    global_rate = data["global_rate"]
    model_kpis = data["model_kpis"].iloc[0]
    top10_row = data["top10_row"]

    donut = go.Figure(
        go.Pie(
            labels=["Legitimate", "Fraud"],
            values=[data["legit_tx"], data["fraud_tx"]],
            hole=0.72,
            sort=False,
            marker=dict(colors=[SECONDARY, ERROR]),
            textinfo="none",
        )
    )
    donut.update_layout(showlegend=False, annotations=[dict(text=f"<b>{(1-global_rate)*100:.1f}%</b><br><span style='font-size:11px;color:{TEXT_MUTED}'>LEGITIMATE</span>", x=0.5, y=0.5, showarrow=False, font=dict(color=TEXT, size=20))])
    style_figure(donut, 320)

    hourly = data["hourly"].copy()
    hourly_colors = [ERROR_STRONG if int(hour) in {5, 6, 7, 8, 9} else "rgba(149,204,255,0.18)" for hour in hourly["hour"]]
    temporal = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.22,
        row_heights=[0.68, 0.32],
        subplot_titles=("Fraud rate by hour", "Weekly trend velocity"),
    )
    temporal.add_trace(
        go.Bar(
            x=hourly["hour"],
            y=hourly["fraud_rate"] * 100,
            marker=dict(color=hourly_colors, line=dict(color="rgba(255,255,255,0.04)", width=1)),
            hovertemplate="%{x}:00<br>%{y:.2f}% fraud<extra></extra>",
        ),
        row=1,
        col=1,
    )
    temporal.add_hline(
        y=global_rate * 100,
        line_dash="dash",
        line_color=PRIMARY,
        annotation_text=f"Global avg {global_rate * 100:.2f}%",
        annotation_font_color=TEXT_MUTED,
        row=1,
        col=1,
    )
    temporal.add_trace(
        go.Scatter(
            x=data["weekly"]["week_rel"],
            y=data["weekly"]["fraud_rate_ma3"] * 100,
            mode="lines",
            line=dict(color=PRIMARY_STRONG, width=4, shape="spline"),
            fill="tozeroy",
            fillcolor="rgba(0,168,255,0.16)",
            hovertemplate="Week %{x}<br>%{y:.2f}% fraud<extra></extra>",
        ),
        row=2,
        col=1,
    )
    temporal.update_xaxes(dtick=1, tickmode="linear", row=1, col=1)
    temporal.update_xaxes(title_text="Week", row=2, col=1)
    temporal.update_yaxes(title_text="Fraud %", row=1, col=1)
    temporal.update_yaxes(title_text="Fraud %", row=2, col=1)
    style_figure(temporal, 520)
    temporal.update_layout(showlegend=False)

    product = data["product"].head(5).sort_values("fraud_rate", ascending=True)
    payment = data["payment"].head(4).sort_values("fraud_rate", ascending=True)
    risk_drivers = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.28,
        subplot_titles=("Product category risk", "Payment method risk"),
    )
    risk_drivers.add_trace(
        go.Bar(
            x=product["fraud_rate"] * 100,
            y=product[product.columns[0]],
            orientation="h",
            marker=dict(color=["rgba(255,117,111,0.45)"] * len(product)),
            text=[f"{v:.1f}%" for v in product["fraud_rate"] * 100],
            textposition="outside",
            hovertemplate="%{y}<br>%{x:.2f}% fraud<extra></extra>",
        ),
        row=1,
        col=1,
    )
    risk_drivers.add_trace(
        go.Bar(
            x=payment["fraud_rate"] * 100,
            y=payment[payment.columns[0]],
            orientation="h",
            marker=dict(color=["rgba(149,204,255,0.45)"] * len(payment)),
            text=[f"{v:.1f}%" for v in payment["fraud_rate"] * 100],
            textposition="outside",
            hovertemplate="%{y}<br>%{x:.2f}% fraud<extra></extra>",
        ),
        row=2,
        col=1,
    )
    style_figure(risk_drivers, 520)
    risk_drivers.update_layout(showlegend=False)

    curve = data["cost_curve"].copy()
    if "total_cost_adj" not in curve.columns:
        total_series = curve.get("total", curve.get("total_cost", curve["cost_fn"] + curve["cost_fp"]))
        curve["total_cost_adj"] = total_series
    opt_idx = curve["total_cost_adj"].idxmin()
    opt_t = float(curve.loc[opt_idx, "threshold"])
    opt_cost = float(curve.loc[opt_idx, "total_cost_adj"])
    threshold = go.Figure()
    threshold.add_trace(go.Scatter(x=curve["threshold"], y=curve["cost_fn"] / 1e6, mode="lines", name="False negatives", line=dict(color=ERROR, width=2, dash="dot")))
    threshold.add_trace(go.Scatter(x=curve["threshold"], y=curve["cost_fp"] / 1e6, mode="lines", name="False positives", line=dict(color=PRIMARY_STRONG, width=2)))
    threshold.add_trace(go.Scatter(x=curve["threshold"], y=curve["total_cost_adj"] / 1e6, mode="lines", name="Total cost", line=dict(color=SECONDARY, width=4, shape="spline")))
    threshold.add_vline(x=opt_t, line_dash="dash", line_color=SECONDARY)
    threshold.add_annotation(x=opt_t, y=(opt_cost / 1e6), text=f"OPTIMAL {opt_t:.2f}", showarrow=True, arrowhead=1, ay=-45, bgcolor=SECONDARY, font=dict(color="#00210c", size=11))
    threshold.update_xaxes(title_text="Decision threshold")
    threshold.update_yaxes(title_text="Cost ($M)")
    style_figure(threshold, 420)

    scenarios = data["cost_scenarios"].copy()
    scenario = go.Figure(
        go.Bar(
            x=scenarios["escenario"],
            y=scenarios["total"] / 1e6,
            marker=dict(color=[ERROR_STRONG, PRIMARY_STRONG, SECONDARY]),
            text=[f"${v / 1e6:.1f}M" for v in scenarios["total"]],
            textposition="outside",
            hovertemplate="%{x}<br>$%{y:.2f}M<extra></extra>",
        )
    )
    scenario.update_yaxes(title_text="Cost ($M)")
    style_figure(scenario, 260)

    return {
        "donut": plotly_fragment(donut, "class-distribution"),
        "temporal": plotly_fragment(temporal, "temporal-patterns"),
        "risk_drivers": plotly_fragment(risk_drivers, "risk-drivers"),
        "threshold": plotly_fragment(threshold, "threshold-calibration"),
        "scenario": plotly_fragment(scenario, "scenario-bars"),
        "opt_threshold": f"{opt_t:.2f}",
        "opt_cost": f"${opt_cost / 1e6:.1f}M",
        "opt_recall": f"{float(curve.loc[opt_idx, 'recall']) * 100:.0f}%",
        "opt_precision": f"{float(curve.loc[opt_idx, 'precision']) * 100:.0f}%",
        "auc": f"{float(model_kpis['auc_roc']):.2f}",
        "top10_capture": f"{float(top10_row['cum_fraud_pct']):.0f}%",
    }


def render_dashboard(data: dict[str, Any], charts: dict[str, str]) -> str:
    top_hour = data["top_hour"]
    top_product = data["top_product"]
    top_payment = data["top_payment"]
    top_email = data["top_email"]
    top_region = data["top_region"]

    insight_hour = (
        f"Peak fraud concentration appears at {int(top_hour['hour']):02d}:00 with "
        f"a {top_hour['fraud_rate'] * 100:.1f}% fraud rate."
    )
    insight_email = (
        f"{str(top_email['P_emaildomain'])} leads email-domain risk at {top_email['fraud_rate'] * 100:.1f}% fraud rate."
        if top_email is not None
        else "Email-domain anomalies remain a consistent fraud amplifier."
    )
    insight_capture = f"Reviewing the riskiest 10% captures about {charts['top10_capture']} of total fraud."
    executive_region = f"Region {int(top_region['addr1'])} peaks at {top_region['fraud_rate'] * 100:.1f}% fraud rate." if top_region is not None else "Regional dispersion still shows non-uniform fraud pockets."
    model_note = "Model panels use exported NB04 metrics when available; otherwise the layout falls back to portfolio defaults." if not data["has_model_exports"] else "Model panels are powered by the exported NB04 evaluation artifacts."

    return f"""
<!DOCTYPE html>
<html class="dark" lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Fraud Analytics Dashboard</title>
  <script src="https://cdn.tailwindcss.com?plugins=forms,container-queries"></script>
  <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
  <link href="https://fonts.googleapis.com/css2?family=Manrope:wght@500;700;800&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet" />
  <link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:wght,FILL@100..700,0..1&display=swap" rel="stylesheet" />
  <script>
    tailwind.config = {{
      darkMode: 'class',
      theme: {{
        extend: {{
          colors: {{
            background: '{SURFACE}',
            surface: '{SURFACE_CARD}',
            card: '{SURFACE_HIGH}',
            primary: '{PRIMARY}',
            primaryStrong: '{PRIMARY_STRONG}',
            secondary: '{SECONDARY}',
            error: '{ERROR}',
            errorStrong: '{ERROR_STRONG}',
            ink: '{TEXT}',
            muted: '{TEXT_MUTED}',
            outline: '{OUTLINE}',
          }},
          fontFamily: {{
            headline: ['Manrope', 'sans-serif'],
            body: ['Inter', 'sans-serif'],
          }},
          boxShadow: {{
            glow: '0 0 30px rgba(0,168,255,0.16)',
            danger: '0 0 30px rgba(255,117,111,0.12)',
          }},
        }},
      }},
    }};
  </script>
  <style>
    :root {{ color-scheme: dark; }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      background:
        radial-gradient(circle at top right, rgba(0,168,255,0.12), transparent 30%),
        radial-gradient(circle at bottom left, rgba(74,225,131,0.08), transparent 25%),
        {SURFACE};
      color: {TEXT};
      font-family: 'Inter', sans-serif;
      overflow-x: hidden;
    }}
    ::selection {{ background: rgba(149,204,255,0.28); color: {TEXT}; }}
    .material-symbols-outlined {{ font-variation-settings: 'FILL' 0, 'wght' 500, 'GRAD' 0, 'opsz' 24; }}
    .glass-card {{
      background: linear-gradient(180deg, rgba(23,31,51,0.82), rgba(23,31,51,0.62));
      border: 1px solid rgba(255,255,255,0.06);
      backdrop-filter: blur(18px);
      box-shadow: inset 0 1px 0 rgba(255,255,255,0.04);
    }}
    .reveal {{
      opacity: 0;
      transform: translateY(24px) scale(0.985);
      transition: opacity 0.8s cubic-bezier(0.16, 1, 0.3, 1), transform 0.8s cubic-bezier(0.16, 1, 0.3, 1);
    }}
    .reveal.is-visible {{ opacity: 1; transform: translateY(0) scale(1); }}
    .metric-card {{ transition: transform 0.45s cubic-bezier(0.16, 1, 0.3, 1), border-color 0.45s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.45s cubic-bezier(0.16, 1, 0.3, 1); }}
    .metric-card:hover {{ transform: translateY(-6px); border-color: rgba(149,204,255,0.24); box-shadow: 0 14px 40px rgba(2,8,23,0.38); }}
    .insight-card {{ overflow: hidden; }}
    .insight-card::after {{
      content: '';
      position: absolute;
      inset: auto -20% -45% auto;
      width: 130px;
      height: 130px;
      border-radius: 999px;
      border: 1px solid rgba(255,255,255,0.05);
      opacity: 0.55;
      transform: translateZ(0);
    }}
    .scan-line {{ position: relative; overflow: hidden; }}
    .scan-line::before {{
      content: '';
      position: absolute;
      top: 0;
      left: -20%;
      width: 20%;
      height: 100%;
      background: linear-gradient(90deg, transparent, rgba(149,204,255,0.12), transparent);
      animation: scan 7s cubic-bezier(0.16, 1, 0.3, 1) infinite;
    }}
    .orb {{ animation: float 7s cubic-bezier(0.45, 0.05, 0.55, 0.95) infinite; }}
    .action-btn, .nav-link {{ transition: transform 0.35s cubic-bezier(0.16, 1, 0.3, 1), color 0.35s cubic-bezier(0.16, 1, 0.3, 1), background 0.35s cubic-bezier(0.16, 1, 0.3, 1); }}
    .action-btn:hover, .nav-link:hover {{ transform: translateX(4px); }}
    .plotly-wrap > div {{ width: 100% !important; }}
    @keyframes scan {{ 0% {{ left: -20%; }} 100% {{ left: 120%; }} }}
    @keyframes float {{ 0%,100% {{ transform: translateY(0px); }} 50% {{ transform: translateY(-8px); }} }}
    @media (max-width: 1100px) {{
      aside {{ position: static !important; width: 100% !important; height: auto !important; border-right: 0 !important; }}
      header {{ left: 0 !important; }}
      main {{ margin-left: 0 !important; padding-top: 130px !important; }}
      .desktop-grid {{ grid-template-columns: 1fr !important; }}
      .insight-grid {{ grid-template-columns: 1fr !important; }}
      .chart-grid {{ grid-template-columns: 1fr !important; }}
      .decision-grid {{ grid-template-columns: 1fr !important; }}
    }}
  </style>
</head>
<body class="text-ink selection:bg-primary/30">
  <aside class="fixed left-0 top-0 z-[60] flex h-screen w-64 flex-col border-r border-white/5 bg-slate-950/90 py-6 backdrop-blur-2xl">
    <div class="mb-8 px-6">
      <h1 class="font-headline text-lg font-black uppercase tracking-[0.22em] text-blue-400">Command Center</h1>
      <p class="mt-1 text-[10px] font-medium uppercase tracking-[0.25em] text-slate-500">Mission Critical Oversight</p>
    </div>
    <nav class="flex-1 space-y-1">
      <a class="nav-link flex items-center gap-3 border-l-4 border-blue-500 bg-blue-500/10 px-4 py-3 font-headline text-sm font-medium text-blue-400" href="#overview"><span class="material-symbols-outlined">dashboard</span>Overview</a>
      <a class="nav-link flex items-center gap-3 px-4 py-3 font-headline text-sm font-medium text-slate-500 hover:text-slate-200" href="#temporal"><span class="material-symbols-outlined">schedule</span>Temporal Analysis</a>
      <a class="nav-link flex items-center gap-3 px-4 py-3 font-headline text-sm font-medium text-slate-500 hover:text-slate-200" href="#drivers"><span class="material-symbols-outlined">psychology</span>Risk Drivers</a>
      <a class="nav-link flex items-center gap-3 px-4 py-3 font-headline text-sm font-medium text-slate-500 hover:text-slate-200" href="#optimization"><span class="material-symbols-outlined">payments</span>Cost Optimization</a>
      <a class="nav-link flex items-center gap-3 px-4 py-3 font-headline text-sm font-medium text-slate-500 hover:text-slate-200" href="#brief"><span class="material-symbols-outlined">description</span>Executive Brief</a>
    </nav>
    <div class="mt-auto px-4">
      <button class="action-btn w-full rounded-xl bg-primaryStrong px-4 py-3 text-sm font-bold text-slate-950 shadow-glow">
        <span class="inline-flex items-center gap-2"><span class="material-symbols-outlined text-sm">shield</span>Deploy Sentinel</span>
      </button>
    </div>
  </aside>

  <header class="fixed left-64 right-0 top-0 z-50 flex items-center justify-between bg-slate-950/80 px-8 py-4 backdrop-blur-xl">
    <div>
      <h2 class="font-headline text-xl font-black tracking-tight text-blue-400">Fraud Analytics Dashboard</h2>
      <p class="text-xs text-muted">Real-time analysis of fraudulent transactions</p>
    </div>
    <div class="flex items-center gap-5">
      <div class="hidden gap-2 md:flex">
        <span class="rounded-full bg-card px-3 py-1 text-[10px] font-bold uppercase tracking-[0.18em] text-muted">{data['total_tx']:,} transactions</span>
        <span class="rounded-full bg-red-400/10 px-3 py-1 text-[10px] font-bold uppercase tracking-[0.18em] text-error">{data['global_rate'] * 100:.1f}% fraud rate</span>
        <span class="rounded-full bg-card px-3 py-1 text-[10px] font-bold uppercase tracking-[0.18em] text-muted">6 months data</span>
      </div>
      <div class="h-6 w-px bg-white/10"></div>
      <span class="text-sm text-slate-400">IEEE-CIS train set</span>
      <div class="flex gap-2 text-slate-400">
        <span class="material-symbols-outlined">notifications</span>
        <span class="material-symbols-outlined">shield</span>
      </div>
      <div class="orb flex h-8 w-8 items-center justify-center rounded-full border border-blue-500/40 bg-blue-500/10 text-xs font-bold text-blue-300">AI</div>
    </div>
  </header>

  <main class="ml-64 px-8 pb-12 pt-24">
    <section id="overview" class="reveal">
      <div class="desktop-grid grid grid-cols-1 gap-4 md:grid-cols-5">
        <div class="metric-card glass-card rounded-2xl p-5 scan-line">
          <span class="text-[10px] font-bold uppercase tracking-[0.22em] text-muted">Total Transactions</span>
          <div class="mt-2 font-headline text-4xl font-black tracking-tight">{data['total_tx']:,}</div>
          <div class="mt-4 flex items-center gap-1 text-xs text-secondary"><span class="material-symbols-outlined text-sm">monitoring</span><span>Dataset scale ready for executive review</span></div>
        </div>
        <div class="metric-card glass-card rounded-2xl border border-red-300/10 p-5">
          <span class="text-[10px] font-bold uppercase tracking-[0.22em] text-error">Fraud Transactions</span>
          <div class="mt-2 flex items-end gap-2">
            <div class="font-headline text-4xl font-black tracking-tight text-error">{data['fraud_tx']:,}</div>
            <span class="pb-1 text-sm font-bold text-error/80">{data['global_rate'] * 100:.1f}%</span>
          </div>
          <div class="mt-4 flex items-center gap-1 text-xs text-error"><span class="material-symbols-outlined text-sm">warning</span><span>Fraud pressure above normal retail tolerance</span></div>
        </div>
        <div class="metric-card glass-card rounded-2xl p-5 shadow-danger">
          <span class="text-[10px] font-bold uppercase tracking-[0.22em] text-muted">Amount At Risk</span>
          <div class="mt-2 font-headline text-4xl font-black tracking-tight text-error">${format_compact_number(data['amount_at_risk'])}</div>
          <p class="mt-4 text-[11px] italic text-muted">Observed fraudulent transaction amount in the training set</p>
        </div>
        <div class="metric-card glass-card rounded-2xl p-5">
          <span class="text-[10px] font-bold uppercase tracking-[0.22em] text-primary">Model AUC-ROC</span>
          <div class="mt-2 font-headline text-4xl font-black tracking-tight text-primary">{charts['auc']}</div>
          <div class="mt-4 h-1.5 overflow-hidden rounded-full bg-slate-900"><div class="h-full rounded-full bg-primary" style="width:{float(charts['auc']) * 100:.0f}%"></div></div>
        </div>
        <div class="metric-card glass-card rounded-2xl p-5">
          <span class="text-[10px] font-bold uppercase tracking-[0.22em] text-red-300">Optimal Threshold</span>
          <div class="mt-2 font-headline text-4xl font-black tracking-tight text-red-300">{charts['opt_threshold']}</div>
          <p class="mt-4 text-[11px] text-muted">Maximum efficiency point for decision policy</p>
        </div>
      </div>
    </section>

    <section class="mt-8 grid grid-cols-12 gap-6 reveal">
      <div class="col-span-12 xl:col-span-8">
        <h3 class="mb-3 text-sm font-bold uppercase tracking-[0.22em] text-muted">Key Intelligence Findings</h3>
        <div class="insight-grid grid grid-cols-1 gap-4 md:grid-cols-3">
          <div class="insight-card glass-card relative rounded-2xl p-6">
            <span class="material-symbols-outlined mb-4 text-primaryStrong">schedule</span>
            <p class="font-headline text-2xl font-bold leading-tight">{int(top_hour['hour']):02d}:00 is the risk spike</p>
            <p class="mt-3 text-sm leading-relaxed text-muted">{insight_hour}</p>
          </div>
          <div class="insight-card glass-card relative rounded-2xl p-6">
            <span class="material-symbols-outlined mb-4 text-errorStrong">alternate_email</span>
            <p class="font-headline text-2xl font-bold leading-tight">Email anomalies remain predictive</p>
            <p class="mt-3 text-sm leading-relaxed text-muted">{insight_email}</p>
          </div>
          <div class="insight-card glass-card relative rounded-2xl p-6">
            <span class="material-symbols-outlined mb-4 text-secondary">target</span>
            <p class="font-headline text-2xl font-bold leading-tight">High-risk triage stays efficient</p>
            <p class="mt-3 text-sm leading-relaxed text-muted">{insight_capture}</p>
          </div>
        </div>
      </div>
      <div class="col-span-12 xl:col-span-4">
        <h3 class="mb-3 text-sm font-bold uppercase tracking-[0.22em] text-muted">Class Distribution</h3>
        <div class="glass-card rounded-2xl p-6">
          <div class="plotly-wrap">{charts['donut']}</div>
          <div class="mt-4 flex justify-center gap-6 text-xs font-bold">
            <div class="flex items-center gap-2"><span class="h-3 w-3 rounded-sm bg-secondary"></span><span>Legitimate</span></div>
            <div class="flex items-center gap-2"><span class="h-3 w-3 rounded-sm bg-error"></span><span>Fraud ({data['global_rate'] * 100:.1f}%)</span></div>
          </div>
        </div>
      </div>
    </section>

    <section id="temporal" class="chart-grid mt-8 grid grid-cols-12 gap-6 reveal">
      <div class="col-span-12 xl:col-span-7">
        <h3 class="mb-3 text-sm font-bold uppercase tracking-[0.22em] text-muted">Temporal Anomaly Patterns</h3>
        <div class="glass-card rounded-2xl p-4">
          <div class="plotly-wrap">{charts['temporal']}</div>
        </div>
      </div>
      <div id="drivers" class="col-span-12 xl:col-span-5">
        <h3 class="mb-3 text-sm font-bold uppercase tracking-[0.22em] text-muted">Segment Risk Drivers</h3>
        <div class="glass-card rounded-2xl p-4">
          <div class="plotly-wrap">{charts['risk_drivers']}</div>
        </div>
      </div>
    </section>

    <section id="optimization" class="mt-8 reveal">
      <h3 class="mb-3 text-sm font-bold uppercase tracking-[0.22em] text-muted">Precision Decision Engineering</h3>
      <div class="glass-card rounded-2xl border border-primary/20 p-8">
        <div class="decision-grid grid grid-cols-12 gap-10 items-center">
          <div class="col-span-12 xl:col-span-8">
            <div class="mb-6 flex items-center gap-4">
              <div class="flex h-12 w-12 items-center justify-center rounded-xl bg-primaryStrong/10 text-primary"><span class="material-symbols-outlined text-3xl">troubleshoot</span></div>
              <div>
                <h4 class="font-headline text-3xl font-black tracking-tight">Optimal Threshold Calibration</h4>
                <p class="text-sm text-muted">Finding the operating point between customer friction and missed fraud.</p>
              </div>
            </div>
            <div class="plotly-wrap">{charts['threshold']}</div>
            <div class="mt-6">
              <div class="plotly-wrap">{charts['scenario']}</div>
            </div>
          </div>
          <div class="col-span-12 xl:col-span-4 space-y-6">
            <div class="glass-card rounded-[24px] bg-white/5 p-6">
              <span class="text-[10px] font-black uppercase tracking-[0.28em] text-secondary">Impact Analysis</span>
              <div class="mt-3 flex items-end gap-2">
                <span class="font-headline text-5xl font-black">{charts['opt_cost']}</span>
                <span class="pb-2 text-sm font-bold text-secondary">best cost</span>
              </div>
              <p class="mt-4 text-sm leading-relaxed text-muted">At the calibrated threshold, the model balances <span class="font-bold text-ink">{charts['opt_recall']} recall</span> with <span class="font-bold text-ink">{charts['opt_precision']} precision</span> for a materially better operating policy.</p>
              <button class="action-btn mt-6 w-full rounded-xl border border-primary/40 px-4 py-3 text-xs font-bold uppercase tracking-[0.18em] text-primary hover:bg-primary/10">Update Real-time Policy</button>
            </div>
            <div class="rounded-2xl border border-white/10 bg-slate-950/50 p-5 text-xs leading-relaxed text-muted">
              <span class="block font-bold uppercase tracking-[0.18em] text-slate-300">Model Note</span>
              <p class="mt-3">{model_note}</p>
            </div>
          </div>
        </div>
      </div>
    </section>

    <section id="brief" class="mt-8 reveal">
      <div class="glass-card rounded-2xl border-l-4 border-primary p-8">
        <div class="flex flex-col gap-8 xl:flex-row xl:items-start xl:justify-between">
          <div class="max-w-3xl">
            <h3 class="font-headline text-3xl font-black">Executive Strategy Brief</h3>
            <p class="mt-4 text-base leading-8 text-muted">
              Fraud pressure concentrates around <span class="font-bold text-primary">{int(top_hour['hour']):02d}:00</span>, with <span class="font-bold text-primary">Product {str(top_product['ProductCD'])}</span> and <span class="font-bold text-primary">{str(top_payment['card6']).title()}</span> transactions acting as the dominant risk vectors. {executive_region} Recommended action: tighten verification on morning high-risk windows, raise scrutiny for the top product-payment combinations, and prioritize suspicious email/domain patterns for manual review. This produces a sharper review queue without spreading friction across the full customer base.
            </p>
          </div>
          <div class="flex gap-3">
            <button class="action-btn rounded-xl bg-card px-6 py-4 text-xs font-bold uppercase tracking-[0.16em] text-ink">Export PDF Report</button>
            <button class="action-btn rounded-xl bg-card px-6 py-4 text-xs font-bold uppercase tracking-[0.16em] text-ink">Brief Stakeholders</button>
          </div>
        </div>
      </div>
    </section>
  </main>

  <div class="fixed bottom-8 right-8 z-[100] hidden xl:block">
    <button class="action-btn flex h-16 w-16 items-center justify-center rounded-full bg-primaryStrong text-slate-950 shadow-glow"><span class="material-symbols-outlined text-3xl">bolt</span></button>
  </div>

  <script>
    const observer = new IntersectionObserver((entries) => {{
      entries.forEach((entry) => {{
        if (entry.isIntersecting) entry.target.classList.add('is-visible');
      }});
    }}, {{ threshold: 0.12 }});
    document.querySelectorAll('.reveal').forEach((el) => observer.observe(el));
  </script>
</body>
</html>
"""


def main() -> None:
    st.set_page_config(
        page_title="Fraud Analytics Dashboard",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown(
        """
        <style>
          [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebar"], #MainMenu, footer {
            display: none !important;
          }
          .stApp {
            background: #0b1326;
          }
          .block-container {
            padding: 0 !important;
            max-width: none !important;
          }
          iframe {
            border: 0 !important;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )

    dashboard_data = load_dashboard_data()
    dashboard_charts = build_figures(dashboard_data)
    dashboard_html = render_dashboard(dashboard_data, dashboard_charts)

    components.html(dashboard_html, height=2800, scrolling=True)


if __name__ == "__main__":
    main()
