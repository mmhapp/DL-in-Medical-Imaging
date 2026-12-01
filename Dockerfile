FROM python:3.11-slim

WORKDIR /app

# Järjestelmäriippuvuudet (tarvittaessa)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -r requirements.txt

COPY xray.py .
# Jos haluat tallentaa kuvat
RUN mkdir -p /app/outputs

CMD ["python", "xray.py"]