FROM python:3.12-slim
WORKDIR /srv/backend
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/ .
COPY knowledge_base/onepiece_knowledge_base.pdf /srv/knowledge_base/onepiece_knowledge_base.pdf
ENV KB_PDF_PATH=/srv/knowledge_base/onepiece_knowledge_base.pdf
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
