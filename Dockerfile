# ---- Stage 1: Build ----
FROM python:3.11-slim AS builder

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# ---- Stage 2: Production ----
FROM python:3.11-slim

WORKDIR /app

# Copy installed packages from builder
RUN useradd -m appuser

# Copy Python packages into the non-root user's home
COPY --from=builder --chown=appuser:appuser /root/.local /home/appuser/.local
ENV PATH=/home/appuser/.local/bin:$PATH
ENV PYTHONPATH=/app/src

# Copy application code
COPY . .

# Create writable runtime directories with correct ownership
RUN mkdir -p /runtime/db /runtime/data /runtime/artifacts /runtime/calibration /runtime/models \
    && chown -R appuser:appuser /app /runtime

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')" || exit 1

CMD ["uvicorn", "fleet_miner.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

