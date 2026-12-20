FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY artifacts ./artifacts
RUN mkdir -p /app/data /app/output
ENTRYPOINT ["python", "-m", "src.predict"]
