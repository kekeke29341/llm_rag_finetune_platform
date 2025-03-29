"""
Evaluation module for LLM models.
"""

import json
import logging
import os
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from sqlalchemy.orm import Session

from app.backend.database import get_db
from app.config import config
from app.models.inference import generate_response

logger = logging.getLogger(__name__)


def evaluate_model_on_queries(
    model,
    queries: List[str],
    reference_answers: List[str],
    documents_list: Optional[List[List[Dict]]] = None,
    db: Optional[Session] = None
) -> Dict[str, float]:
    """
    Evaluate a model on a set of queries with reference answers.
    
    Args:
        model: Model instance to evaluate.
        queries: List of queries.
        reference_answers: List of reference answers.
        documents_list: Optional list of documents for each query.
        db: Optional database session.
        
    Returns:
        Dictionary of evaluation metrics.
    """
    if len(queries) != len(reference_answers):
        raise ValueError("Number of queries and reference answers must be the same")
    
    # Generate documents if not provided
    if documents_list is None:
        from app.rag.retriever import retrieve_relevant_documents
        
        documents_list = []
        for query in queries:
            documents = retrieve_relevant_documents(query, db=db)
            documents_list.append(documents)
    
    # Generate responses
    responses = []
    for i, (query, documents) in enumerate(zip(queries, documents_list)):
        logger.info(f"Generating response for query {i+1}/{len(queries)}")
        response = generate_response(model, query, documents)
        responses.append(response)
    
    # Compute metrics
    metrics = compute_evaluation_metrics(responses, reference_answers)
    
    return metrics


def compute_evaluation_metrics(
    predictions: List[str],
    references: List[str]
) -> Dict[str, float]:
    """
    Compute evaluation metrics for generated responses.
    
    Args:
        predictions: List of generated responses.
        references: List of reference answers.
        
    Returns:
        Dictionary of evaluation metrics.
    """
    metrics = {}
    
    try:
        import evaluate
        
        # ROUGE scores for text generation
        rouge = evaluate.load("rouge")
        rouge_scores = rouge.compute(
            predictions=predictions,
            references=references,
            use_stemmer=True
        )
        
        # Add ROUGE scores to metrics
        metrics.update({
            "rouge1": rouge_scores["rouge1"],
            "rouge2": rouge_scores["rouge2"],
            "rougeL": rouge_scores["rougeL"],
        })
        
        # BLEU score
        bleu = evaluate.load("bleu")
        bleu_score = bleu.compute(
            predictions=[pred.split() for pred in predictions],
            references=[[ref.split()] for ref in references]
        )
        metrics["bleu"] = bleu_score["bleu"]
        
        # Exact match
        exact_matches = sum(pred.strip() == ref.strip() for pred, ref in zip(predictions, references))
        metrics["exact_match"] = exact_matches / len(predictions)
        
    except ImportError:
        logger.warning("evaluate package not installed, using basic metrics")
        
        # Basic exact match
        exact_matches = sum(pred.strip() == ref.strip() for pred, ref in zip(predictions, references))
        metrics["exact_match"] = exact_matches / len(predictions)
    
    return metrics


def evaluate_retrieval_quality(
    queries: List[str],
    retrieved_documents_list: List[List[Dict]],
    relevant_document_ids: List[List[int]],
) -> Dict[str, float]:
    """
    Evaluate the quality of document retrieval.
    
    Args:
        queries: List of queries.
        retrieved_documents_list: List of retrieved documents for each query.
        relevant_document_ids: List of relevant document IDs for each query.
        
    Returns:
        Dictionary of retrieval metrics.
    """
    metrics = {}
    
    # Compute precision, recall, F1 for each query
    precisions = []
    recalls = []
    f1_scores = []
    
    for retrieved_docs, relevant_ids in zip(retrieved_documents_list, relevant_document_ids):
        retrieved_ids = [doc.get("id") for doc in retrieved_docs]
        
        # Compute true positives
        true_positives = set(retrieved_ids).intersection(set(relevant_ids))
        
        # Precision: TP / (TP + FP)
        precision = len(true_positives) / len(retrieved_ids) if retrieved_ids else 0
        
        # Recall: TP / (TP + FN)
        recall = len(true_positives) / len(relevant_ids) if relevant_ids else 0
        
        # F1: 2 * (precision * recall) / (precision + recall)
        f1 = 2 * (precision * recall) / (precision + recall) if precision + recall > 0 else 0
        
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
    
    # Add metrics
    metrics["precision"] = np.mean(precisions)
    metrics["recall"] = np.mean(recalls)
    metrics["f1"] = np.mean(f1_scores)
    
    return metrics


def compare_models(
    model_a,
    model_b,
    test_queries: List[str],
    reference_answers: Optional[List[str]] = None,
    documents_list: Optional[List[List[Dict]]] = None,
    db: Optional[Session] = None
) -> Dict[str, Dict[str, float]]:
    """
    Compare two models on a set of test queries.
    
    Args:
        model_a: First model instance.
        model_b: Second model instance.
        test_queries: List of test queries.
        reference_answers: Optional list of reference answers.
        documents_list: Optional list of documents for each query.
        db: Optional database session.
        
    Returns:
        Dictionary with metrics for each model.
    """
    # Generate documents if not provided
    if documents_list is None:
        from app.rag.retriever import retrieve_relevant_documents
        
        documents_list = []
        for query in test_queries:
            documents = retrieve_relevant_documents(query, db=db)
            documents_list.append(documents)
    
    # Generate responses from model A
    responses_a = []
    for i, (query, documents) in enumerate(zip(test_queries, documents_list)):
        logger.info(f"Generating response from model A for query {i+1}/{len(test_queries)}")
        response = generate_response(model_a, query, documents)
        responses_a.append(response)
    
    # Generate responses from model B
    responses_b = []
    for i, (query, documents) in enumerate(zip(test_queries, documents_list)):
        logger.info(f"Generating response from model B for query {i+1}/{len(test_queries)}")
        response = generate_response(model_b, query, documents)
        responses_b.append(response)
    
    result = {
        "model_a": {
            "name": model_a.model_name,
            "provider": model_a.provider,
            "responses": responses_a,
        },
        "model_b": {
            "name": model_b.model_name,
            "provider": model_b.provider,
            "responses": responses_b,
        }
    }
    
    # Compute metrics if reference answers provided
    if reference_answers:
        if len(test_queries) != len(reference_answers):
            raise ValueError("Number of queries and reference answers must be the same")
        
        metrics_a = compute_evaluation_metrics(responses_a, reference_answers)
        metrics_b = compute_evaluation_metrics(responses_b, reference_answers)
        
        result["model_a"]["metrics"] = metrics_a
        result["model_b"]["metrics"] = metrics_b
    
    return result


def load_evaluation_dataset(
    file_path: str
) -> Tuple[List[str], List[str]]:
    """
    Load an evaluation dataset from a file.
    
    Args:
        file_path: Path to the dataset file.
        
    Returns:
        Tuple of (queries, reference_answers).
    """
    file_extension = os.path.splitext(file_path)[1].lower()
    
    try:
        if file_extension == ".jsonl":
            # JSONL format, one JSON object per line
            queries = []
            references = []
            
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        example = json.loads(line)
                        query = example.get("query") or example.get("question") or example.get("input")
                        reference = example.get("answer") or example.get("reference") or example.get("output")
                        
                        if query and reference:
                            queries.append(query)
                            references.append(reference)
        
        elif file_extension == ".json":
            # JSON format, array of objects
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                
                if isinstance(data, list):
                    queries = []
                    references = []
                    
                    for example in data:
                        query = example.get("query") or example.get("question") or example.get("input")
                        reference = example.get("answer") or example.get("reference") or example.get("output")
                        
                        if query and reference:
                            queries.append(query)
                            references.append(reference)
                
                elif isinstance(data, dict):
                    queries = data.get("queries", [])
                    references = data.get("references", [])
        
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
        
        return queries, references
    
    except Exception as e:
        logger.exception(f"Error loading evaluation dataset from {file_path}: {e}")
        raise
    """