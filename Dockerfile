FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY analyst ./analyst
COPY data/chunks.jsonl ./data/chunks.jsonl
ENV ANALYST_BACKEND=azure PYTHONUNBUFFERED=1
# run without root
RUN useradd --uid 10001 --create-home app && chown -R app /app
USER 10001
EXPOSE 8000
CMD ["uvicorn", "analyst.api:app", "--host", "0.0.0.0", "--port", "8000"]
