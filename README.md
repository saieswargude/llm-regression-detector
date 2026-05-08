# LLM Regression Detection System

A CI/CD-style evaluation pipeline that automatically tests LLM-powered summarization features against a golden dataset, detecting quality regressions before they reach production.

## Features

- **Multi-dimensional scoring**: key fact coverage, LLM-as-judge quality, length compliance, latency, token usage
- **Regression thresholds**: warnings at 3% delta, critical alerts at 8% delta
- **Drift detection**: 7-run moving average catches gradual model degradation
- **CI integration**: GitHub Actions blocks PR merges on critical regressions
- **Slack alerts**: color-coded notifications with score breakdowns
- **Streamlit dashboard**: score history, trend charts, drift visualization

## Setup

### 1. Clone and install

```bash
git clone <your-repo>
cd llm-regression-detector
pip install -r requirements.txt
```

### 2. Set environment variables

```bash
export OPENAI_API_KEY=sk-...
export SLACK_WEBHOOK_URL=https://hooks.slack.com/services/...  # optional
```

### 3. Run evals locally

```bash
cd evals
python runner.py
```

### 4. View dashboard

```bash
streamlit run dashboard/app.py
```

### 5. Run with Docker

```bash
docker build -t llm-eval .
docker run -e OPENAI_API_KEY=$OPENAI_API_KEY -v $(pwd)/results:/app/results llm-eval
```

## GitHub Actions Setup

Add these secrets to your repository (Settings → Secrets → Actions):

- `OPENAI_API_KEY` — your OpenAI API key
- `SLACK_WEBHOOK_URL` — your Slack incoming webhook URL

The workflow triggers automatically when files in `prompts/` or `evals/golden_dataset.json` change.

## Project Structure

```
llm-regression-detector/
├── evals/
│   ├── golden_dataset.json    # 25 summarization examples with expected outputs
│   ├── runner.py              # main eval orchestrator
│   ├── scorer.py              # multi-dimensional scoring + regression detection
│   └── drift.py               # 7-run moving average drift detection
├── prompts/
│   └── summarize.txt          # prompt template (edit this to trigger CI)
├── results/
│   └── history.json           # append-only run log (auto-created)
├── dashboard/
│   └── app.py                 # Streamlit dashboard
├── .github/workflows/
│   └── eval.yml               # GitHub Actions CI workflow
├── notify.py                  # Slack webhook notifier
├── Dockerfile
└── requirements.txt
```

## Scoring Dimensions

| Metric | Description | Regression threshold |
|--------|-------------|----------------------|
| Key fact coverage | % of expected key facts present in generated summary | Warn 3%, Critical 8% |
| Judge score | LLM-as-judge quality rating (1–10) | Warn 3%, Critical 8% |
| Length OK % | % of summaries within expected word count range | Warn 3%, Critical 8% |

## Drift Detection

The drift detector analyzes the last 7 runs using linear regression on each metric. A negative slope beyond the threshold triggers an alert:

- **Warn**: slope ≤ -0.005 per run
- **Critical**: slope ≤ -0.015 per run

## Customization

- **Add examples**: append to `evals/golden_dataset.json`
- **Change model**: set `EVAL_MODEL` env var
- **Adjust thresholds**: edit `WARN_DELTA` / `CRITICAL_DELTA` in `scorer.py`
- **Change prompt**: edit `prompts/summarize.txt` (triggers CI automatically)
