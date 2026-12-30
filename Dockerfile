# ── F1-SIS FastAPI Backend ─────────────────────────────────────────────────────
# Hugging Face Spaces requires port 7860.
# Build: docker build -t f1-sis-api .
# Run locally: docker run -p 7860:7860 f1-sis-api
# ──────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

# System deps needed by LightGBM / CatBoost / FastF1
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first so requirements-api.txt does not pull full CUDA wheels,
# then install only the lean runtime Python deps needed by the FastAPI server
COPY requirements-api.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-api.txt

# Keep memory footprint small for 512 MB hosts (e.g. Render free tier)
ENV MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

# Copy application source, pre-trained models, and dry race lap CSVs
COPY src/ ./src/
COPY models/ ./models/
COPY data_fastf1_v1/laps/ ./data_fastf1_v1/laps/

# Pre-create FastF1 cache directory so it doesn't try to write outside /app
ENV FASTF1_CACHE=/app/cache
RUN mkdir -p /app/cache

# HF Spaces runs the container as a non-root user; ensure /app is writable
RUN chmod -R 777 /app/cache

# Expose the port Hugging Face Spaces expects
EXPOSE 7860

# Allow overriding the port for local testing
ENV PORT=7860

# CORS_ORIGINS is read by main.py at startup (see src/api/main.py)
# Set it to your Vercel URL in the HF Space secrets UI:
#   CORS_ORIGINS=https://your-app.vercel.app
ENV CORS_ORIGINS="*"

CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT}"]
