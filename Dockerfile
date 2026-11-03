FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends default-jre-headless && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
# data/export and data/index are mounted or baked in by the release job (built offline, not in git)
ENV EVIDENCE_ROOT=/app LLM_PROVIDER=openai_compatible
EXPOSE 8000
CMD ["uvicorn", "evidence.api:app", "--host", "0.0.0.0", "--port", "8000"]
