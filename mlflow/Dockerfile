FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY main.py tracking.py database.py registry.py serving.py ./
COPY experiments ./experiments
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
