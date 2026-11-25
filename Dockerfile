# Multi-stage / Production Dockerfile for UVH-26 4-Way Traffic System
FROM python:3.11-slim

# Prevent interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    DATA_DIR=/app/data \
    HOST=0.0.0.0 \
    PORT=8000

# Install system runtime libraries (curl for healthcheck, libglib/libgl for OpenCV headless)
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

# Copy application source code
COPY . /app

# Create necessary persistent runtime data directories with write permissions
RUN mkdir -p /app/data /app/uploads /app/weights && \
    chown -R trafficuser:trafficgroup /app

# Switch to non-root user
USER trafficuser

# Expose Dashboard & API port
EXPOSE 8000

# Healthcheck verifies FastAPI endpoint responsiveness
HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:${PORT}/api/state || exit 1

# Standard entrypoint executes dashboard server and integrated traffic orchestrator
CMD ["python", "dashboard/server.py"]
