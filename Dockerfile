# tono — backend Python (FastAPI) que também serve o frontend estático.
FROM python:3.11-slim

# Dependências de sistema para librosa/soundfile.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Instala as libs Python primeiro (melhor cache de camadas).
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# Código.
COPY backend ./backend
COPY frontend ./frontend

EXPOSE 3055
ENV PORT=3055
ENV PYTHONUNBUFFERED=1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "3055"]
