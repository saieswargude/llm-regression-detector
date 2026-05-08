import statistics
from typing import Optional

DRIFT_WINDOW = 7
DRIFT_WARN_SLOPE = -0.005
DRIFT_CRITICAL_SLOPE = -0.015


def compute_slope(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    x_mean = (n - 1) / 2
    y_mean = statistics.mean(values)
    numerator = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(values))
    denominator = sum((i - x_mean) ** 2 for i in range(n))
    return numerator / denominator if denominator != 0 else 0.0


def detect_drift(history: list[dict]) -> Optional[dict]:
    if len(history) < DRIFT_WINDOW:
        return None

    window = history[-DRIFT_WINDOW:]

    metrics = {
        "avg_key_fact_coverage": [r["avg_key_fact_coverage"] for r in window],
        "avg_judge_score": [r["avg_judge_score"] / 10 for r in window],
        "pct_length_ok": [r["pct_length_ok"] for r in window],
    }

    drift_alerts = []

    for metric, values in metrics.items():
        slope = compute_slope(values)
        moving_avg = statistics.mean(values)

        if slope <= DRIFT_CRITICAL_SLOPE:
            drift_alerts.append({
                "metric": metric,
                "level": "critical",
                "slope": round(slope, 6),
                "moving_avg": round(moving_avg, 4),
                "window_values": [round(v, 4) for v in values]
            })
        elif slope <= DRIFT_WARN_SLOPE:
            drift_alerts.append({
                "metric": metric,
                "level": "warn",
                "slope": round(slope, 6),
                "moving_avg": round(moving_avg, 4),
                "window_values": [round(v, 4) for v in values]
            })

    if not drift_alerts:
        return None

    worst = "critical" if any(a["level"] == "critical" for a in drift_alerts) else "warn"
    return {
        "drift_detected": True,
        "level": worst,
        "window_size": DRIFT_WINDOW,
        "alerts": drift_alerts
    }


def get_baseline(history: list[dict]) -> Optional[dict]:
    passing = [r for r in history if r.get("status") == "pass"]
    return passing[-1] if passing else (history[-1] if history else None)
