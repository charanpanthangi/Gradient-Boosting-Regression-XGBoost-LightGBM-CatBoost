FROM python:3.11-slim

# System dependencies for LightGBM/CatBoost
RUN apt-get update \ 
    && apt-get install -y --no-install-recommends \
       build-essential \
       libgomp1 \
       ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "app/main.py"]
