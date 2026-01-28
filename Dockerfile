# ---- base ----
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=1200

RUN apt-get update && apt-get install -y --no-install-recommends \
      libglib2.0-0 libjpeg62-turbo libpng16-16 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- install Torch CPU FIRST ---
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.2.2+cpu torchvision==0.17.2+cpu

# then the rest of your stack (includes timm)
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

# copy code + model
COPY app/ /app/app/
COPY models/ /app/models/

ENV MODEL_PATH=/app/models/efficientnet_b0_best.pth
EXPOSE 8080
CMD ["python","-m","uvicorn","app.app:app","--host","0.0.0.0","--port","8080"]
