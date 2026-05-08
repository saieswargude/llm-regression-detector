import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

HISTORY_PATH = Path(__file__).parent.parent / "results" / "history.json"

st.set_page_config(page_title="LLM Regression Dashboard", layout="wide")
st.title("LLM Regression Detection Dashboard")


@st.cache_data(ttl=30)
def load_history():
    if not HISTORY_PATH.exists():
        return []
    with open(HISTORY_PATH) as f:
        return json.load(f)


history = load_history()

if not history:
    st.info("No eval runs yet. Run `python evals/runner.py` to generate data.")
    st.stop()

rows = []
for r in history:
    rows.append({
        "run_id": r["run_id"][:8],
        "timestamp": pd.to_datetime(r["timestamp"], unit="s"),
        "model": r["model"],
        "status": r["status"],
        "key_fact_coverage": r["avg_key_fact_coverage"],
        "judge_score": r["avg_judge_score"],
        "length_ok": r["pct_length_ok"],
        "latency_ms": r["avg_latency_ms"],
        "cost_usd": r["total_cost_usd"],
        "regressions": len(r.get("regressions", [])),
        "drift": bool(r.get("drift")),
    })

df = pd.DataFrame(rows)

latest = df.iloc[-1]
col1, col2, col3, col4, col5 = st.columns(5)
status_color = {"pass": "normal", "warn": "inverse", "critical": "off"}.get(latest["status"], "normal")
col1.metric("Status", latest["status"].upper())
col2.metric("Key Fact Coverage", f"{latest['key_fact_coverage']:.1%}")
col3.metric("Judge Score", f"{latest['judge_score']:.2f}/10")
col4.metric("Length OK", f"{latest['length_ok']:.1%}")
col5.metric("Avg Latency", f"{latest['latency_ms']:.0f}ms")

st.divider()

if len(df) > 1:
    st.subheader("Score trends")

    window = 7
    df["fact_ma"] = df["key_fact_coverage"].rolling(window, min_periods=1).mean()
    df["judge_ma"] = (df["judge_score"] / 10).rolling(window, min_periods=1).mean()

    fig = go.Figure()

    status_colors = {"pass": "#36a64f", "warn": "#FFA500", "critical": "#FF0000"}
    for _, row in df.iterrows():
        fig.add_shape(
            type="rect",
            x0=row["timestamp"] - pd.Timedelta(hours=12),
            x1=row["timestamp"] + pd.Timedelta(hours=12),
            y0=0, y1=1,
            fillcolor=status_colors.get(row["status"], "#aaaaaa"),
            opacity=0.08,
            layer="below",
            line_width=0
        )

    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["key_fact_coverage"],
        name="Key fact coverage", mode="lines+markers",
        line=dict(color="#636EFA"), marker=dict(size=6)
    ))
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["fact_ma"],
        name=f"Fact coverage ({window}-run MA)", mode="lines",
        line=dict(color="#636EFA", dash="dot", width=1.5)
    ))
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["judge_score"] / 10,
        name="Judge score (normalized)", mode="lines+markers",
        line=dict(color="#EF553B"), marker=dict(size=6)
    ))
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["judge_ma"],
        name=f"Judge score ({window}-run MA)", mode="lines",
        line=dict(color="#EF553B", dash="dot", width=1.5)
    ))
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["length_ok"],
        name="Length OK %", mode="lines+markers",
        line=dict(color="#00CC96"), marker=dict(size=6)
    ))

    fig.update_layout(
        height=380,
        yaxis=dict(range=[0, 1.05], tickformat=".0%"),
        xaxis_title=None,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=0, r=0, t=40, b=0)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Latency & cost over time")
    fig2 = px.line(
        df, x="timestamp", y="latency_ms",
        title=None, labels={"latency_ms": "Avg latency (ms)"},
        markers=True
    )
    fig2.update_layout(height=250, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Run history")
display_df = df[["timestamp", "run_id", "model", "status", "key_fact_coverage",
                  "judge_score", "length_ok", "latency_ms", "cost_usd", "regressions"]].copy()
display_df = display_df.sort_values("timestamp", ascending=False)
display_df["key_fact_coverage"] = display_df["key_fact_coverage"].map("{:.1%}".format)
display_df["judge_score"] = display_df["judge_score"].map("{:.2f}".format)
display_df["length_ok"] = display_df["length_ok"].map("{:.1%}".format)
display_df["latency_ms"] = display_df["latency_ms"].map("{:.0f}ms".format)
display_df["cost_usd"] = display_df["cost_usd"].map("${:.4f}".format)

def color_status(val):
    colors = {"pass": "background-color:#d4edda", "warn": "background-color:#fff3cd", "critical": "background-color:#f8d7da"}
    return colors.get(val, "")

st.dataframe(
    display_df.rename(columns={
        "key_fact_coverage": "Fact Coverage",
        "judge_score": "Judge Score",
        "length_ok": "Length OK",
        "latency_ms": "Latency",
        "cost_usd": "Cost",
        "run_id": "Run ID",
        "regressions": "Regressions"
    }),
    use_container_width=True,
    hide_index=True
)

latest_full = history[-1]
if latest_full.get("regressions"):
    st.subheader("Latest regressions")
    reg_df = pd.DataFrame(latest_full["regressions"])
    st.dataframe(reg_df, use_container_width=True, hide_index=True)

if latest_full.get("drift"):
    st.subheader("Drift alerts")
    drift = latest_full["drift"]
    st.warning(f"Drift detected ({drift['level'].upper()}) across last {drift['window_size']} runs")
    drift_df = pd.DataFrame(drift["alerts"])
    st.dataframe(drift_df, use_container_width=True, hide_index=True)
