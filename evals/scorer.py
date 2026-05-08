import json
import time
import statistics
from dataclasses import dataclass, asdict
from typing import Optional
import openai

WARN_DELTA = 0.03
CRITICAL_DELTA = 0.08

JUDGE_PROMPT = """You are an expert evaluator assessing the quality of an AI-generated summary.

Original text:
{original}

Reference summary (gold standard):
{reference}

Generated summary:
{generated}

Score the generated summary on a scale of 1-10 based on:
- Factual accuracy (are all facts correct and no hallucinations?)
- Coverage (are the key points captured?)
- Conciseness (is it appropriately brief without being vague?)
- Fluency (is it well-written and clear?)

Respond with ONLY a JSON object in this exact format:
{{"score": <number 1-10>, "reasoning": "<one sentence explanation>"}}"""


@dataclass
class SampleScore:
    sample_id: str
    category: str
    key_fact_coverage: float
    length_ok: bool
    judge_score: float
    judge_reasoning: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    generated_summary: str


@dataclass
class RunScore:
    run_id: str
    timestamp: float
    model: str
    prompt_hash: str
    num_samples: int
    avg_key_fact_coverage: float
    avg_judge_score: float
    pct_length_ok: float
    avg_latency_ms: float
    avg_input_tokens: float
    avg_output_tokens: float
    total_cost_usd: float
    sample_scores: list
    status: str = "pass"
    regressions: list = None

    def __post_init__(self):
        if self.regressions is None:
            self.regressions = []


def score_key_facts(generated: str, key_facts: list[str]) -> float:
    generated_lower = generated.lower()
    hits = sum(1 for fact in key_facts if any(
        word.lower() in generated_lower
        for word in fact.split()
        if len(word) > 3
    ))
    return hits / len(key_facts) if key_facts else 0.0


def score_length(generated: str, length_range: list[int]) -> bool:
    word_count = len(generated.split())
    return length_range[0] <= word_count <= length_range[1]


def score_with_judge(
    client: openai.OpenAI,
    original: str,
    reference: str,
    generated: str,
    model: str = "gpt-4o-mini"
) -> tuple[float, str]:
    prompt = JUDGE_PROMPT.format(
        original=original,
        reference=reference,
        generated=generated
    )
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    raw = response.choices[0].message.content.strip()
    parsed = json.loads(raw)
    return float(parsed["score"]), parsed["reasoning"]


def score_sample(
    client: openai.OpenAI,
    sample: dict,
    generated_summary: str,
    latency_ms: float,
    usage: dict,
    judge_model: str = "gpt-4o-mini"
) -> SampleScore:
    key_fact_coverage = score_key_facts(generated_summary, sample["key_facts"])
    length_ok = score_length(generated_summary, sample["expected_length_range"])
    judge_score, judge_reasoning = score_with_judge(
        client,
        sample["input"],
        sample["expected_summary"],
        generated_summary,
        judge_model
    )
    return SampleScore(
        sample_id=sample["id"],
        category=sample["category"],
        key_fact_coverage=key_fact_coverage,
        length_ok=length_ok,
        judge_score=judge_score,
        judge_reasoning=judge_reasoning,
        latency_ms=latency_ms,
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        generated_summary=generated_summary
    )


def aggregate_run(
    sample_scores: list[SampleScore],
    run_id: str,
    model: str,
    prompt_hash: str,
    cost_per_1k_input: float = 0.00015,
    cost_per_1k_output: float = 0.0006
) -> RunScore:
    n = len(sample_scores)
    avg_fact = statistics.mean(s.key_fact_coverage for s in sample_scores)
    avg_judge = statistics.mean(s.judge_score for s in sample_scores)
    pct_len = sum(1 for s in sample_scores if s.length_ok) / n
    avg_lat = statistics.mean(s.latency_ms for s in sample_scores)
    avg_in_tok = statistics.mean(s.input_tokens for s in sample_scores)
    avg_out_tok = statistics.mean(s.output_tokens for s in sample_scores)
    total_cost = (
        sum(s.input_tokens for s in sample_scores) / 1000 * cost_per_1k_input +
        sum(s.output_tokens for s in sample_scores) / 1000 * cost_per_1k_output
    )
    return RunScore(
        run_id=run_id,
        timestamp=time.time(),
        model=model,
        prompt_hash=prompt_hash,
        num_samples=n,
        avg_key_fact_coverage=round(avg_fact, 4),
        avg_judge_score=round(avg_judge, 4),
        pct_length_ok=round(pct_len, 4),
        avg_latency_ms=round(avg_lat, 2),
        avg_input_tokens=round(avg_in_tok, 2),
        avg_output_tokens=round(avg_out_tok, 2),
        total_cost_usd=round(total_cost, 6),
        sample_scores=[asdict(s) for s in sample_scores]
    )


def detect_regression(
    current: RunScore,
    baseline: Optional[RunScore]
) -> RunScore:
    if baseline is None:
        current.status = "pass"
        return current

    metrics = {
        "avg_key_fact_coverage": (current.avg_key_fact_coverage, baseline["avg_key_fact_coverage"]),
        "avg_judge_score": (current.avg_judge_score / 10, baseline["avg_judge_score"] / 10),
        "pct_length_ok": (current.pct_length_ok, baseline["pct_length_ok"]),
    }

    worst_status = "pass"
    regressions = []

    for metric, (curr_val, base_val) in metrics.items():
        if base_val == 0:
            continue
        delta = (base_val - curr_val) / base_val
        if delta >= CRITICAL_DELTA:
            regressions.append({
                "metric": metric,
                "level": "critical",
                "delta": round(delta, 4),
                "baseline": round(base_val, 4),
                "current": round(curr_val, 4)
            })
            worst_status = "critical"
        elif delta >= WARN_DELTA:
            regressions.append({
                "metric": metric,
                "level": "warn",
                "delta": round(delta, 4),
                "baseline": round(base_val, 4),
                "current": round(curr_val, 4)
            })
            if worst_status != "critical":
                worst_status = "warn"

    current.status = worst_status
    current.regressions = regressions
    return current
