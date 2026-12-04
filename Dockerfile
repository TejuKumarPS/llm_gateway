FROM python:3.12-slim

WORKDIR /opt/gateway

# Install dependencies first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-cache tiktoken BPE encoding so runtime never stalls on first request
ENV TIKTOKEN_CACHE_DIR=/opt/gateway/.tiktoken_cache
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')"

# Copy application code and Alembic config
COPY alembic.ini .
COPY app/ app/
COPY config/ config/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
