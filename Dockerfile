FROM python:3.11-slim
RUN apt-get update && apt-get install -y build-essential libeccodes0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY app /app
COPY config /config
ENV DATA_DIR=/data MODE=prod
EXPOSE 8000 8501
CMD ["sh","-c","uvicorn main:app --host 0.0.0.0 --port 8000 & streamlit run ui.py --server.address 0.0.0.0 --server.port 8501"]
