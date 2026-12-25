FROM python:3.13-slim

# Environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user \
    YOLO_CONFIG_DIR=/home/user/.config/Ultralytics \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

# Linux system dependencies
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root application user
RUN useradd -m -u 1000 user

USER user

ENV PATH="/home/user/.local/bin:$PATH"

WORKDIR /home/user/app

# Install CPU-only PyTorch
RUN python -m pip install --user \
    torch==2.16.0 \
    torchvision==0.29.2 \
    --index-url https://download.pytorch.org/whl/cpu

# Install application dependencies
COPY --chown=user:user requirements-deploy.txt .

RUN python -m pip install --user \
    -r requirements-deploy.txt

# Verify dependencies
RUN python -m pip check

# Copy application files
COPY --chown=user:user . .

# Create required directories
RUN mkdir -p models/easyocr reports

# Download EasyOCR model weights
RUN python -c "import easyocr; easyocr.Reader(['en'], gpu=False, model_storage_directory='models/easyocr', download_enabled=True)"

# Verify complete AI pipeline
RUN python verify_environment.py

# Install test dependency
RUN python -m pip install --user pytest

# Run automated tests
RUN python -m pytest tests -q

# Hugging Face Spaces application port
EXPOSE 7860

# Start Streamlit
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=7860", "--server.headless=true", "--browser.gatherUsageStats=false"]