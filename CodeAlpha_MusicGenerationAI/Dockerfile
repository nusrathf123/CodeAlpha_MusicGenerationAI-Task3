FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

# Train a demo model at build time so the container works immediately
RUN python src/train.py --epochs 30 || true

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
