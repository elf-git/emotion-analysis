# MoodLens backend for a Hugging Face Space (Docker SDK).
# Runs the FastAPI server on port 7860 with the text, face, voice and Whisper models baked in.
# Build locally:  docker build -t moodlens-api .
# Run locally:    docker run -p 7860:7860 -e CORS_ORIGINS=http://localhost:3000 moodlens-api
FROM python:3.11-slim

# ffmpeg extracts audio from video; libgl1/libglib2.0-0 are needed by OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libsndfile1 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces run the container as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image about 3 GB smaller than the default CUDA build
RUN pip install --user torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user requirements.txt .
RUN pip install --user -r requirements.txt

COPY --chown=user backend/ backend/
COPY --chown=user ml/ ml/
COPY --chown=user configs/ configs/
COPY --chown=user exports/ exports/
COPY --chown=user checkpoints/ checkpoints/

# Download every model at build time so the Space does not fetch 1.5 GB on each cold start
RUN python -c "from ml.pretrained_models import warm_up; warm_up(); \
from ml.multilingual.speech_processor import MultilingualSpeechProcessor as S; \
assert S.get_whisper_model() is not None, 'Whisper failed to load'"

RUN mkdir -p data/cached_clips

# Comma separated list of frontend origins allowed to call the API (set as a Space variable)
ENV CORS_ORIGINS=http://localhost:3000
EXPOSE 7860
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
