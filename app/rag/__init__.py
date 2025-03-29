# app/rag/__init__.py
"""
RAG (Retrieval-Augmented Generation) module for the LLM RAG Fine-tuning Platform.
"""

from app.rag.document_processor import (
    load_processed_document,
    process_document
)
from app.rag.embeddings import (
    compute_similarity,
    get_embeddings,
    get_single_embedding
)
from app.rag.indexer import (
    delete_document_from_index,
    get_document_index,
    index_document
)
from app.rag.retriever import (
    get_document_content,
    retrieve_document_by_id,
    retrieve_relevant_documents
)
