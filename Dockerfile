# RAG Arena -- app container.
# Runs the scraping/embedding/insertion/retrieval scripts. The three databases
# (Postgres, Neo4j, Mongo) are separate services in docker-compose.yml --
# this container just needs network access to them, not to run them itself.
# (Mongo is logging-only now -- see docker-compose.yml's comment on why the
# Multimodal/CLIP room was dropped.)

FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scripts/ ./scripts/
COPY data/ ./data/
COPY cli.py .

CMD ["bash"]
