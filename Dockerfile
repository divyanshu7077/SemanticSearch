FROM python:3.11-slim

WORKDIR /app

ENV PIP_DEFAULT_TIMEOUT=120
ENV PIP_RETRIES=10

COPY requirements.txt pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .

COPY data ./data
COPY models ./models

EXPOSE 8000

CMD ["uvicorn", "semantic_search.api:app", "--host", "0.0.0.0", "--port", "8000"]