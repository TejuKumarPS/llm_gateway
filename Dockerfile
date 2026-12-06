FROM python:3.12-slim

WORKDIR /opt/gateway

# Install CPU-only PyTorch wheel first so sentence-transformers never pulls CUDA/NVIDIA bloat
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install remaining Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-cache tiktoken BPE encoding and all-MiniLM-L6-v2 weights so runtime never downloads
ENV TIKTOKEN_CACHE_DIR=/opt/gateway/.tiktoken_cache
ENV HF_HOME=/opt/gateway/.hf_cache
ENV SENTENCE_TRANSFORMERS_HOME=/opt/gateway/.hf_cache
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')" && \
    python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1

# Copy application code and Alembic config
COPY alembic.ini .
COPY app/ app/
COPY config/ config/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
