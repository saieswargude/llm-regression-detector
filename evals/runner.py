from pathlib import Path
from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")

import hashlib
import json
import os
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import openai

from scorer import score_sample, aggregate_run, detect_regression
from drift import detect_drift, get_baseline

DATASET_PATH = Path(__file__).parent / "golden_dataset.json"
PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "summarize.txt"
HISTORY_PATH = Path(__file__).parent.parent / "results" / "history.json"
MODEL = os.getenv("EVAL_MODEL", "gpt-4o-mini")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-4o-mini")


def load_history() -> list[dict]:
    if HISTORY_PATH.exists():
        with open(HISTORY_PATH) as f:
            return json.load(f)
    return []


def save_history(history: list[dict]):
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)


def hash_prompt(prompt_text: str) -> str:
    return hashlib.sha256(prompt_text.encode()).hexdigest()[:12]


def run_sample(
    client: openai.OpenAI,
    sample: dict,
    prompt_template: str
) -> tuple[str, float, dict]:
    prompt = prompt_template.replace("{input}", sample["input"])
    start = time.monotonic()
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    latency_ms = (time.monotonic() - start) * 1000
    generated = response.choices[0].message.content.strip()
    usage = {
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens
    }
    return generated, latency_ms, usage


def print_run_summary(run_score, drift_result):
    status_icon = {"pass": "✅", "warn": "⚠️", "critical": "🚨"}.get(run_score.status, "❓")
    print(f"\n{status_icon} Run {run_score.run_id[:8]} — Status: {run_score.status.upper()}")
    print(f"   Model: {run_score.model} | Samples: {run_score.num_samples} | Cost: ${run_score.total_cost_usd:.4f}")
    print(f"   Key fact coverage : {run_score.avg_key_fact_coverage:.1%}")
    print(f"   Judge score       : {run_score.avg_judge_score:.2f}/10")
    print(f"   Length OK         : {run_score.pct_length_ok:.1%}")
    print(f"   Avg latency       : {run_score.avg_latency_ms:.0f}ms")

    if run_score.regressions:
        print("\n   Regressions detected:")
        for r in run_score.regressions:
            icon = "🚨" if r["level"] == "critical" else "⚠️"
            print(f"   {icon} {r['metric']}: {r['baseline']:.3f} → {r['current']:.3f} (Δ {r['delta']:.1%})")

    if drift_result:
        drift_icon = "🚨" if drift_result["level"] == "critical" else "⚠️"
        print(f"\n   {drift_icon} Drift detected across {drift_result['window_size']}-run window:")
        for alert in drift_result["alerts"]:
            print(f"      {alert['metric']}: slope={alert['slope']:.5f}, avg={alert['moving_avg']:.3f}")


def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not set", file=sys.stderr)
        sys.exit(1)

    client = openai.OpenAI(api_key=api_key)

    with open(DATASET_PATH) as f:
        dataset = json.load(f)

    with open(PROMPT_PATH) as f:
        prompt_template = f.read()

    prompt_hash = hash_prompt(prompt_template)
    run_id = str(uuid.uuid4())

    print(f"Starting eval run {run_id[:8]}...")
    print(f"Model: {MODEL} | Samples: {len(dataset)} | Prompt hash: {prompt_hash}")

    sample_scores = []
    for i, sample in enumerate(dataset):
        print(f"  [{i+1}/{len(dataset)}] {sample['id']}...", end=" ", flush=True)
        try:
            generated, latency_ms, usage = run_sample(client, sample, prompt_template)
            score = score_sample(client, sample, generated, latency_ms, usage, JUDGE_MODEL)
            sample_scores.append(score)
            print(f"judge={score.judge_score:.1f} facts={score.key_fact_coverage:.0%} {int(latency_ms)}ms")
        except Exception as e:
            print(f"ERROR: {e}")
            continue

    run_score = aggregate_run(sample_scores, run_id, MODEL, prompt_hash)

    history = load_history()
    baseline = get_baseline(history)
    run_score = detect_regression(run_score, baseline)

    history_without_samples = [
        {k: v for k, v in r.items() if k != "sample_scores"}
        for r in history
    ]
    drift_result = detect_drift(history_without_samples + [asdict(run_score)])

    run_score_dict = asdict(run_score)
    run_score_dict["drift"] = drift_result
    history.append(run_score_dict)
    save_history(history)

    print_run_summary(run_score, drift_result)

    if run_score.status == "critical":
        print("\nBLOCKING: Critical regression detected. Failing CI.")
        sys.exit(1)
    elif run_score.status == "warn" or drift_result:
        print("\nWARNING: Quality degradation detected.")
        sys.exit(0)
    else:
        print("\nAll checks passed.")
        sys.exit(0)


if __name__ == "__main__":
    main()
