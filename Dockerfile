FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --timeout 120 --retries 5 -r requirements.txt

COPY src/ src/

EXPOSE 8501

CMD ["streamlit", "run", "src/ui.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
