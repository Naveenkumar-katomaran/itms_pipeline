# ============================================================
# ITMS Unified Pipeline — Optimized GPU Inference
# ============================================================
# Supports Streamer, Plate Engine, OCR Engine, and MinIO Upload.
# ============================================================

FROM nvidia/cuda:13.0.0-devel-ubuntu22.04

# Set shell to bash for better formatting/handling
SHELL ["/bin/bash", "-c"]

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Install system dependencies
# - libGL for OpenCV
# - libglib2.0 for gstreamer/ffmpeg
# - python3-pip for package management
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-dev \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    libsm6 \
    libxext6 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip

# Install Python requirements
COPY requirements-gpu.txt .

RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130

RUN pip install --no-cache-dir -r requirements-gpu.txt


# Copy application code
# We copy specific files to maximize layer caching
COPY streamer.py gpu_plate_engine.py gpu_ocr_engine.py minio_upload.py ./
COPY config.json ./
COPY tools ./tools
COPY cameras ./cameras

# Create logs directory
RUN mkdir -p logs

# Default command (can be overridden in docker-compose)
CMD ["python3", "streamer.py"]
