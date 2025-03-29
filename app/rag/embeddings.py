"""
Text embedding module for the RAG system.
"""

import logging
from typing import List, Optional, Union

import torch
from sentence_transformers import SentenceTransformer

from app.config import config

logger = logging.getLogger(__name__)

# Global embedding model instance
_embedding_model = None


def get_embedding_model() -> SentenceTransformer:
    """
    Get the embedding model instance.
    
    Returns:
        SentenceTransformer model.
    """
    global _embedding_model
    
    if _embedding_model is None:
        logger.info(f"Loading embedding model: {config.rag.embedding_model}")
        
        # Determine device
        device = config.rag.embedding_device
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            device = "cpu"
        
        # Load model
        _embedding_model = SentenceTransformer(config.rag.embedding_model, device=device)
        
        logger.info(f"Embedding model loaded on {device}")
    
    return _embedding_model


def get_embeddings(texts: List[str], batch_size: int = 32) -> List[List[float]]:
    """
    Get embeddings for a list of texts.
    
    Args:
        texts: List of text strings to embed.
        batch_size: Batch size for embedding.
        
    Returns:
        List of embedding vectors.
    """
    if not texts:
        return []
    
    model = get_embedding_model()
    
    try:
        # Process in batches for memory efficiency
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            batch_embeddings = model.encode(batch, convert_to_numpy=True).tolist()
            embeddings.extend(batch_embeddings)
        
        return embeddings
    
    except Exception as e:
        logger.exception(f"Error computing embeddings: {e}")
        raise


def get_single_embedding(text: str) -> List[float]:
    """
    Get embedding for a single text.
    
    Args:
        text: Text to embed.
        
    Returns:
        Embedding vector.
    """
    return get_embeddings([text])[0]


def compute_similarity(
    embedding1: List[float],
    embedding2: List[float]
) -> float:
    """
    Compute cosine similarity between two embeddings.
    
    Args:
        embedding1: First embedding vector.
        embedding2: Second embedding vector.
        
    Returns:
        Cosine similarity score.
    """
    import numpy as np
    
    # Convert to numpy arrays
    vec1 = np.array(embedding1)
    vec2 = np.array(embedding2)
    
    # Compute cosine similarity
    similarity = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    
    return float(similarity)
