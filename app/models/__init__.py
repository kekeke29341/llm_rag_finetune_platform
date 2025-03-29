"""
Models module for the LLM RAG Fine-tuning Platform.
"""

from app.models.base import BaseModel, get_model_instance
from app.models.evaluation import (
    compare_models,
    compute_evaluation_metrics,
    evaluate_model_on_queries,
    evaluate_retrieval_quality,
    load_evaluation_dataset
)
from app.models.finetune import start_training
from app.models.inference import (
    generate_direct_response,
    generate_response
)
from app.models.model_registry import (
    delete_model,
    discover_local_models,
    get_model_by_id,
    get_model_by_name,
    initialize_default_models,
    list_available_models,
    register_model,
    update_model
)

