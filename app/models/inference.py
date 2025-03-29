"""
Inference module for LLM models.
"""

import logging
from typing import Dict, List, Optional, Union

from app.config import config

logger = logging.getLogger(__name__)


def generate_response(
    model,
    query: str,
    documents: List[Dict],
    max_length: Optional[int] = None,
    temperature: Optional[float] = 0.7,
    top_p: Optional[float] = 0.9,
) -> str:
    """
    Generate a response using the RAG approach.
    
    Args:
        model: Model instance to use for generation.
        query: User query.
        documents: Retrieved relevant documents.
        max_length: Maximum length of generated text.
        temperature: Sampling temperature.
        top_p: Nucleus sampling parameter.
        
    Returns:
        Generated response.
    """
    logger.info(f"Generating response for query: {query[:100]}...")
    
    try:
        # Generate response with context
        response = model.generate_with_context(
            query,
            documents,
            max_length=max_length,
            temperature=temperature,
            top_p=top_p
        )
        
        logger.info(f"Generated response of length {len(response)}")
        
        return response
    
    except Exception as e:
        logger.exception(f"Error generating response: {e}")
        return f"Error generating response: {str(e)}"


def generate_direct_response(
    model,
    prompt: str,
    max_length: Optional[int] = None,
    temperature: Optional[float] = 0.7,
    top_p: Optional[float] = 0.9,
) -> str:
    """
    Generate a direct response without RAG context.
    
    Args:
        model: Model instance to use for generation.
        prompt: Input prompt.
        max_length: Maximum length of generated text.
        temperature: Sampling temperature.
        top_p: Nucleus sampling parameter.
        
    Returns:
        Generated response.
    """
    logger.info(f"Generating direct response for prompt: {prompt[:100]}...")
    
    try:
        # Generate response directly
        response = model.generate(
            prompt,
            max_length=max_length,
            temperature=temperature,
            top_p=top_p
        )
        
        logger.info(f"Generated direct response of length {len(response)}")
        
        return response
    
    except Exception as e:
        logger.exception(f"Error generating direct response: {e}")
        return f"Error generating response: {str(e)}"


def batch_generate_responses(
    model,
    queries: List[str],
    documents_list: List[List[Dict]],
    max_length: Optional[int] = None,
    temperature: Optional[float] = 0.7,
    top_p: Optional[float] = 0.9,
) -> List[str]:
    """
    Generate responses for a batch of queries.
    
    Args:
        model: Model instance to use for generation.
        queries: List of user queries.
        documents_list: List of retrieved documents for each query.
        max_length: Maximum length of generated text.
        temperature: Sampling temperature.
        top_p: Nucleus sampling parameter.
        
    Returns:
        List of generated responses.
    """
    logger.info(f"Generating responses for {len(queries)} queries")
    
    responses = []
    
    for i, (query, documents) in enumerate(zip(queries, documents_list)):
        logger.info(f"Generating response for query {i+1}/{len(queries)}")
        
        response = generate_response(
            model,
            query,
            documents,
            max_length=max_length,
            temperature=temperature,
            top_p=top_p
        )
        
        responses.append(response)
    
    return responses
