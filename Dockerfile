FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY evals/ ./evals/
COPY prompts/ ./prompts/
COPY notify.py .

RUN mkdir -p results

ENV EVAL_MODEL=gpt-4o-mini
ENV JUDGE_MODEL=gpt-4o-mini

CMD ["python", "evals/runner.py"]
