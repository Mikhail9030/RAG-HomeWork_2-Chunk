# RAG Chunking Pipeline

Production-ready пайплайн разбиения подготовленных документов (`data/prepared/documents.jsonl`) на семантические чанки для embeddings и retrieval.

## Установка

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Базовый режим (работает с --no-prefect)
pip install -e .

# Полный режим с Prefect, MLflow и опциональным LlamaIndex fallback
pip install -e ".[all]"