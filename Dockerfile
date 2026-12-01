# The HTTP API (api/app.py) as one container image.
#
# What is NOT inside the image (on purpose):
#   - secrets (.env): passed at start with -e / --env-file
#   - the fine-tuned model (2.2 GB, licensed training data): downloaded at start
#     from the private Hugging Face repo, using HF_TOKEN
#   - private data, evals, training code: not needed to answer questions
#
# Run:
#   docker build -t legal-rag .
#   docker run -p 8000:8000 --env-file .env legal-rag
# Needed env: DATABASE_URL, OPENAI_API_KEY, LLM_MODEL, EMBED_MODEL, HF_TOKEN
# (EMBED_MODEL = the Hugging Face repo id, e.g. deniztt1/bge-m3-legal)

FROM python:3.14-slim

# No .pyc files, logs straight to the console
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# Packages first: this layer is cached and only rebuilt when requirements change.
# CPU-only torch: the server has no GPU, and the GPU build is ~3 GB bigger.
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# Only the code the API needs
COPY api/ api/
COPY search/ search/
COPY answer/ answer/

# Do not run as root
RUN useradd --create-home appuser && mkdir -p /app/.cache && chown -R appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
