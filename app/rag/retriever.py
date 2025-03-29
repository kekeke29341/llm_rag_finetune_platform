"""
Document retriever for the RAG system.
"""

import logging
from typing import Dict, List, Optional, Union

from sqlalchemy.orm import Session

from app.backend.database import get_db
from app.config import config
from app.rag.embeddings import get_single_embedding
from app.rag.indexer import get_document_index

logger = logging.getLogger(__name__)


def retrieve_relevant_documents(
    query: str,
    top_k: Optional[int] = None,
    similarity_threshold: Optional[float] = None,
    db: Optional[Session] = None
) -> List[Dict]:
    """
    Retrieve relevant documents for a query.
    
    Args:
        query: Query text.
        top_k: Number of results to return.
        similarity_threshold: Minimum similarity score.
        db: Optional database session.
        
    Returns:
        List of relevant document chunks.
    """
    # Set defaults from config
    if top_k is None:
        top_k = config.rag.top_k_retrieval
    
    if similarity_threshold is None:
        similarity_threshold = config.rag.similarity_threshold
    
    # Get database session if not provided
    close_db = False
    if db is None:
        db = next(get_db())
        close_db = True
    
    try:
        # Get document index
        index = get_document_index()
        
        # Get query embedding
        query_embedding = get_single_embedding(query)
        
        # Search the index
        search_results = index.search(query_embedding, top_k)
        
        # Filter by similarity threshold
        filtered_results = [
            result for result in search_results
            if result["similarity"] >= similarity_threshold
        ]
        
        # Get document details from database
        from app.backend.models import Document
        
        result_with_details = []
        
        for result in filtered_results:
            document = db.query(Document).filter(Document.id == result["document_id"]).first()
            
            if document:
                result_with_details.append({
                    "id": document.id,
                    "title": document.title,
                    "content": result["text"],
                    "source_path": document.source_path,
                    "doc_type": document.doc_type,
                    "metadata": result["metadata"],
                    "score": result["similarity"],
                    "rank": result["rank"]
                })
        
        logger.info(f"Retrieved {len(result_with_details)} documents for query: {query[:100]}...")
        
        return result_with_details
    
    except Exception as e:
        logger.exception(f"Error retrieving documents: {e}")
        return []
    
    finally:
        if close_db:
            db.close()


def retrieve_document_by_id(
    document_id: int,
    db: Optional[Session] = None
) -> Optional[Dict]:
    """
    Retrieve a document by ID.
    
    Args:
        document_id: Document ID.
        db: Optional database session.
        
    Returns:
        Document details.
    """
    # Get database session if not provided
    close_db = False
    if db is None:
        db = next(get_db())
        close_db = True
    
    try:
        from app.backend.models import Document
        
        document = db.query(Document).filter(Document.id == document_id).first()
        
        if document:
            return {
                "id": document.id,
                "title": document.title,
                "source_path": document.source_path,
                "processed_path": document.processed_path,
                "doc_type": document.doc_type,
                "is_indexed": document.is_indexed,
                "metadata": document.metadata_dict
            }
        
        return None
    
    except Exception as e:
        logger.exception(f"Error retrieving document by ID: {e}")
        return None
    
    finally:
        if close_db:
            db.close()


def get_document_content(document_id: int) -> Optional[str]:
    """
    Get the content of a document.
    
    Args:
        document_id: Document ID.
        
    Returns:
        Document content.
    """
    # Get document details
    document = retrieve_document_by_id(document_id)
    
    if not document:
        logger.error(f"Document with ID {document_id} not found")
        return None
    
    try:
        from app.rag.document_processor import load_processed_document
        
        # Load processed document if available
        if document.get("processed_path"):
            chunks = load_processed_document(document["processed_path"])
            
            if chunks:
                # Combine all chunks
                return "\n\n".join(chunk["text"] for chunk in chunks)
        
        # Fall back to raw document
        with open(document["source_path"], "r", encoding="utf-8") as f:
            return f.read()
    
    except Exception as e:
        logger.exception(f"Error getting document content: {e}")
        return None
