import json
import os
import sys
import urllib.request


def send_slack_alert(run: dict, drift: dict = None):
    webhook_url = os.getenv("SLACK_WEBHOOK_URL")
    if not webhook_url:
        print("SLACK_WEBHOOK_URL not set, skipping notification.")
        return

    status = run.get("status", "pass")
    color = {"pass": "#36a64f", "warn": "#FFA500", "critical": "#FF0000"}.get(status, "#aaaaaa")
    status_emoji = {"pass": ":white_check_mark:", "warn": ":warning:", "critical": ":rotating_light:"}.get(status, ":question:")

    fields = [
        {"title": "Key Fact Coverage", "value": f"{run['avg_key_fact_coverage']:.1%}", "short": True},
        {"title": "Judge Score", "value": f"{run['avg_judge_score']:.2f}/10", "short": True},
        {"title": "Length OK", "value": f"{run['pct_length_ok']:.1%}", "short": True},
        {"title": "Avg Latency", "value": f"{run['avg_latency_ms']:.0f}ms", "short": True},
        {"title": "Cost", "value": f"${run['total_cost_usd']:.4f}", "short": True},
        {"title": "Model", "value": run['model'], "short": True},
    ]

    if run.get("regressions"):
        reg_text = "\n".join(
            f"{'🚨' if r['level'] == 'critical' else '⚠️'} `{r['metric']}`: "
            f"{r['baseline']:.3f} → {r['current']:.3f} (Δ {r['delta']:.1%})"
            for r in run["regressions"]
        )
        fields.append({"title": "Regressions", "value": reg_text, "short": False})

    if drift and drift.get("drift_detected"):
        drift_text = "\n".join(
            f"{'🚨' if a['level'] == 'critical' else '⚠️'} `{a['metric']}`: slope={a['slope']:.5f}"
            for a in drift["alerts"]
        )
        fields.append({"title": f"Drift (last {drift['window_size']} runs)", "value": drift_text, "short": False})

    payload = {
        "attachments": [
            {
                "color": color,
                "title": f"{status_emoji} LLM Eval — {status.upper()} | Run `{run['run_id'][:8]}`",
                "fields": fields,
                "footer": "LLM Regression Detector",
                "ts": int(run["timestamp"])
            }
        ]
    }

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=data,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as resp:
        if resp.status != 200:
            print(f"Slack error: {resp.status}", file=sys.stderr)
        else:
            print(f"Slack alert sent: {status.upper()}")


if __name__ == "__main__":
    history_path = "results/history.json"
    with open(history_path) as f:
        history = json.load(f)
    if history:
        latest = history[-1]
        send_slack_alert(latest, latest.get("drift"))
