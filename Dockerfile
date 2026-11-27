# Production Dockerfile for UVH-26 Autonomous Traffic Intelligence Center
FROM python:3.11-slim

# Prevent interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    DATA_DIR=/app/data \
    DB_PATH=/app/data/analytics.db \
    HOST=0.0.0.0 \
    PORT=8000 \
    UVH_MODE=PRODUCTION \
    UVH_APP_MODE=PROTOTYPE \
    UVH26_IMMEDIATE_EMERGENCY_PUBLICATION=true \
    UVH26_EMERGENCY_CANDIDATE_BURST=true \
    UVH_TRAFFIC_CADENCE=4

# Install system runtime libraries (curl for healthcheck, libglib/libgl for OpenCV)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Create application directory
WORKDIR /app

# Install Python dependencies first for caching efficiency
COPY requirements.txt /app/requirements.txt
RUN pip install --default-timeout=1000 --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Create a non-root runtime user for security
RUN groupadd -g 10001 trafficgroup && \
    useradd -u 10001 -g trafficgroup -m -s /bin/bash trafficuser

# Copy application source code (.dockerignore excludes .env, scratch, audit, custom uploads)
COPY . /app

# Create persistent writable directories and remove any accidentally staged env secrets
RUN rm -f /app/.env /app/.env.local && \
    mkdir -p /app/data /app/uploads/custom /app/weights && \
    chown -R trafficuser:trafficgroup /app

# Switch to non-root user
USER trafficuser

# Expose Dashboard & API port
EXPOSE 8000

# Healthcheck verifies public read-only /api/state responsiveness
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:${PORT}/api/state || exit 1

# Single-worker Uvicorn required because VideoPipeline, DecisionStore, SignalFSM & SessionManager are in-memory
# dashboard/server.py reads HOST/PORT env vars and launches uvicorn.run(app, ..., workers=1)
CMD ["python", "dashboard/server.py"]
