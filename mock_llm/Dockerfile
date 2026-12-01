FROM python:3.12-slim

WORKDIR /opt/mock_llm

COPY mock_llm/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY mock_llm/ mock_llm/

EXPOSE 8001

CMD ["uvicorn", "mock_llm.main:app", "--host", "0.0.0.0", "--port", "8001"]
