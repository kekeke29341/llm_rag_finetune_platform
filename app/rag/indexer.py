"""
Indexer for the RAG system, handles creation and management of vector indices.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import faiss
import numpy as np
from sqlalchemy.orm import Session

from app.backend.database import get_db
from app.config import config
from app.rag.embeddings import get_embeddings

logger = logging.getLogger(__name__)


class DocumentIndex:
    """Manages document indices for vector search."""
    
    def __init__(self, index_path: Optional[Union[str, Path]] = None):
        """
        Initialize the document indexer.
        
        Args:
            index_path: Path to store the index, defaults to config.
        """
        self.index_path = Path(index_path) if index_path else config.rag.vector_store_path
        self.index_path.mkdir(parents=True, exist_ok=True)
        
        self.index_file = self.index_path / "faiss_index.index"
        self.metadata_file = self.index_path / "document_metadata.json"
        
        # Initialize or load index
        self._load_or_create_index()
    
    def _load_or_create_index(self) -> None:
        """Load existing index or create a new one."""
        if self.index_file.exists() and self.metadata_file.exists():
            logger.info(f"Loading existing index from {self.index_file}")
            self.index = faiss.read_index(str(self.index_file))
            
            with open(self.metadata_file, "r") as f:
                self.document_metadata = json.load(f)
            
            logger.info(f"Loaded index with {self.index.ntotal} vectors")
        else:
            logger.info("Creating new index")
            # Create a new index with the correct dimensionality
            self.index = faiss.IndexFlatL2(config.rag.embedding_dimension)
            self.document_metadata = {
                "documents": {},
                "chunks": {}
            }
    
    def save(self) -> None:
        """Save the index and metadata to disk."""
        logger.info(f"Saving index with {self.index.ntotal} vectors to {self.index_file}")
        faiss.write_index(self.index, str(self.index_file))
        
        with open(self.metadata_file, "w") as f:
            json.dump(self.document_metadata, f)
    
    def add_document(
        self, 
        document_id: int, 
        chunks: List[Dict[str, Any]], 
        embeddings: Optional[List[List[float]]] = None
    ) -> None:
        """
        Add a document to the index.
        
        Args:
            document_id: ID of the document.
            chunks: List of text chunks with their metadata.
            embeddings: Optional pre-computed embeddings.
        """
        # Ensure document_id is a string in the metadata
        doc_id_str = str(document_id)
        
        # Store document metadata
        self.document_metadata["documents"][doc_id_str] = {
            "id": document_id,
            "chunk_ids": [],
            "chunk_count": len(chunks)
        }
        
        # Get embeddings if not provided
        if embeddings is None:
            chunk_texts = [chunk["text"] for chunk in chunks]
            embeddings = get_embeddings(chunk_texts)
        
        # Add each chunk to the index
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            # Generate a chunk ID
            chunk_id = f"{doc_id_str}_{i}"
            
            # Add to metadata
            self.document_metadata["chunks"][chunk_id] = {
                "document_id": document_id,
                "chunk_index": i,
                "text": chunk["text"],
                "metadata": chunk.get("metadata", {})
            }
            
            self.document_metadata["documents"][doc_id_str]["chunk_ids"].append(chunk_id)
            
            # Add to index
            vector = np.array(embedding).astype(np.float32).reshape(1, -1)
            self.index.add(vector)
        
        logger.info(f"Added document {document_id} with {len(chunks)} chunks to index")
        
        # Save after each document addition
        self.save()
    
    def search(
        self, 
        query_embedding: List[float], 
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search the index for similar chunks.
        
        Args:
            query_embedding: Embedding vector of the query.
            top_k: Number of results to return.
            
        Returns:
            List of search results with metadata.
        """
        if self.index.ntotal == 0:
            logger.warning("Index is empty, returning empty results")
            return []
        
        # Convert embedding to numpy array
        query_vector = np.array(query_embedding).astype(np.float32).reshape(1, -1)
        
        # Search the index
        distances, indices = self.index.search(query_vector, min(top_k, self.index.ntotal))
        
        # Prepare results
        results = []
        
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            # Get the document and chunk info
            chunk_id = list(self.document_metadata["chunks"].keys())[idx]
            chunk_info = self.document_metadata["chunks"][chunk_id]
            
            doc_id = chunk_info["document_id"]
            doc_info = self.document_metadata["documents"][str(doc_id)]
            
            results.append({
                "document_id": doc_id,
                "chunk_id": chunk_id,
                "chunk_index": chunk_info["chunk_index"],
                "text": chunk_info["text"],
                "metadata": chunk_info.get("metadata", {}),
                "similarity": 1.0 - min(1.0, dist),  # Convert distance to similarity
                "rank": i + 1
            })
        
        return results
    
    def delete_document(self, document_id: int) -> bool:
        """
        Delete a document from the index.
        
        Args:
            document_id: ID of the document to delete.
            
        Returns:
            True if document was deleted, False otherwise.
        """
        doc_id_str = str(document_id)
        
        if doc_id_str not in self.document_metadata["documents"]:
            logger.warning(f"Document {document_id} not found in index")
            return False
        
        # Unfortunately, FAISS doesn't support direct removal of vectors
        # We need to rebuild the index without the document
        
        # Get all chunk IDs that are not part of this document
        doc_info = self.document_metadata["documents"][doc_id_str]
        doc_chunk_ids = set(doc_info["chunk_ids"])
        
        # Collect all chunks and their embeddings except those from this document
        keep_chunks = []
        keep_embeddings = []
        
        for chunk_id, chunk_info in self.document_metadata["chunks"].items():
            if chunk_id not in doc_chunk_ids:
                keep_chunks.append(chunk_info)
                
                # We need to recompute the embeddings since we don't store them
                text = chunk_info["text"]
                embedding = get_embeddings([text])[0]
                keep_embeddings.append(embedding)
        
        # Create a new index
        new_index = faiss.IndexFlatL2(config.rag.embedding_dimension)
        
        # Add the kept embeddings
        if keep_embeddings:
            vectors = np.array(keep_embeddings).astype(np.float32)
            new_index.add(vectors)
        
        # Update the index and metadata
        self.index = new_index
        
        # Remove document from metadata
        del self.document_metadata["documents"][doc_id_str]
        
        # Remove chunks from metadata
        for chunk_id in doc_chunk_ids:
            if chunk_id in self.document_metadata["chunks"]:
                del self.document_metadata["chunks"][chunk_id]
        
        logger.info(f"Deleted document {document_id} from index")
        
        # Save the updated index
        self.save()
        
        return True


# Global index instance
_document_index = None


def get_document_index() -> DocumentIndex:
    """
    Get the document index singleton.
    
    Returns:
        DocumentIndex instance.
    """
    global _document_index
    
    if _document_index is None:
        _document_index = DocumentIndex()
    
    return _document_index


def index_document(
    document_id: int, 
    document_path: str, 
    db: Optional[Session] = None
) -> bool:
    """
    Index a document.
    
    Args:
        document_id: ID of the document.
        document_path: Path to the processed document.
        db: Optional database session.
        
    Returns:
        True if successful, False otherwise.
    """
    from app.rag.document_processor import load_processed_document
    
    # Get database session if not provided
    close_db = False
    if db is None:
        db = next(get_db())
        close_db = True
    
    try:
        # Get document index
        index = get_document_index()
        
        # Load processed document chunks
        chunks = load_processed_document(document_path)
        
        if not chunks:
            logger.error(f"No chunks found in processed document {document_path}")
            return False
        
        # Get embeddings
        chunk_texts = [chunk["text"] for chunk in chunks]
        embeddings = get_embeddings(chunk_texts)
        
        # Add to index
        index.add_document(document_id, chunks, embeddings)
        
        # Update document status in database
        from app.backend.models import Document
        
        document = db.query(Document).filter(Document.id == document_id).first()
        if document:
            document.is_indexed = True
            db.commit()
        
        return True
    
    except Exception as e:
        logger.exception(f"Error indexing document {document_id}: {e}")
        return False
    
    finally:
        if close_db:
            db.close()


def delete_document_from_index(document_id: int) -> bool:
    """
    Delete a document from the index.
    
    Args:
        document_id: ID of the document to delete.
        
    Returns:
        True if successful, False otherwise.
    """
    try:
        index = get_document_index()
        return index.delete_document(document_id)
    except Exception as e:
        logger.exception(f"Error deleting document {document_id} from index: {e}")
        return False
