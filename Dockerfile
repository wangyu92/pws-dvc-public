FROM nvcr.io/nvidia/pytorch:25.12-py3

WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsm6 \
    libxext6 \
    git \
    wget \
    unzip \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN pip install --upgrade pip

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download NLTK data for evaluation metrics
RUN python -c "import nltk; nltk.download('punkt'); nltk.download('averaged_perceptron_tagger')"

# Set environment variables
ENV PYTHONPATH=/workspace:$PYTHONPATH
ENV TOKENIZERS_PARALLELISM=false
ENV CUDA_LAUNCH_BLOCKING=0

# Create necessary directories
RUN mkdir -p /workspace/data /workspace/checkpoints /workspace/logs

# Default command
CMD ["bash"]
