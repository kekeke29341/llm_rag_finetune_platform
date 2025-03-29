"""
Model registry for managing available models.
"""

import json
import logging
import os
from typing import Dict, List, Optional, Union

from sqlalchemy.orm import Session

from app.backend.database import get_db
from app.backend.models import Model
from app.config import config

logger = logging.getLogger(__name__)


def list_available_models(db: Optional[Session] = None) -> List[Dict]:
    """
    List all available models in the registry.
    
    Args:
        db: Optional database session.
        
    Returns:
        List of model information dictionaries.
    """
    # Get database session if not provided
    close_db = False
    if db is None:
        db = next(get_db())
        close_db = True
    
    try:
        models = db.query(Model).all()
        
        model_list = []
        for model in models:
            model_list.append({
                "id": model.id,
                "name": model.name,
                "provider": model.provider,
                "base_model": model.base_model,
                "is_finetuned": model.is_finetuned,
                "model_path": model.model_path,
                "description": model.description,
                "parameters": model.parameters_dict,
                "created_at": model.created_at.isoformat(),
                "updated_at": model.updated_at.isoformat()
            })
        
        return model_list
    
    finally:
        if close_db:
            db.close()


def get_model_by_id(
    model_id: int,
    db: Optional[Session] = None
) -> Optional[Dict]:
    """
    Get model information by ID.
    
    Args:
        model_id: Model ID.
        db: Optional database session.
        
    Returns:
        Model information dictionary or None if not found.
    """
    # Get database session if not provided
    close_db = False
    if db is None:
        db = next(get_db())
        close_db = True
    
    try:
        model = db.query(Model).filter(Model.id == model_id).first()
        
        if model:
            return {
                "id": model.id,
                "name": model.name,
                "provider": model.provider,
                "base_model": model.base_model,
                "is_finetuned": model.is_finetuned,
                "model_path": model.model_path,
                "description": model.description,
                "parameters": model.parameters_dict,
                "created_at": model.created_at.isoformat(),
                "updated_at": model.updated_at.isoformat()
            }
        
        return None
    
    finally:
        if close_db:
            db.close()


def get_model_by_name(
    model_name: str,
    db: Optional[Session] = None
) -> Optional[Dict]:
    """
    Get model information by name.
    
    Args:
        model_name: Model name.
        db: Optional database session.
        
    Returns:
        Model information dictionary or None if not found.
    """
    # Get database session if not provided
    close_db = False
    if db is None:
        db = next(get_db())
        close_db = True
    
    try:
        model = db.query(Model).filter(Model.name == model_name).first()
        
        if model:
            return {
                "id": model.id,
                "name": model.name,
                "provider": model.provider,
                "base_model": model.base_model,
                "is_finetuned": model.is_finetuned,
                "model_path": model.model_path,
                "description": model.description,
                "parameters": model.parameters_dict,
                "created_at": model.created_at.isoformat(),
                "updated_at": model.updated_at.isoformat()
            }
        
        return None
    
    finally:
        if close_db:
            db.close()


def register_model(
    name: str,
    provider: str,
    base_model: Optional[str] = None,
    is_finetuned: bool = False,
    model_path: Optional[str] = None,
    description: Optional[str] = None,
    parameters: Optional[Union[Dict, str]] = None,
    db: Optional[Session] = None
) -> Dict:
    """
    Register a new model in the registry.
    
    Args:
        name: Model name.
        provider: Model provider.
        base_model: Base model name for fine-tuned models.
        is_finetuned: Whether the model is fine-tuned.
        model_path: Path to the model.
        description: Model description.
        parameters: Model parameters.
        db: Optional database session.
        
    Returns:
        Created model information dictionary.
    """
    # Get database session if not provided
    close_db = False
    if db is None:
        db = next(get_db())
        close_db = True
    
    try:
        # Check if model already exists
        existing_model = db.query(Model).filter(Model.name == name).first()
        
        if existing_model:
            raise ValueError(f"Model with name '{name}' already exists")
        
        # Convert parameters to JSON string if provided as dictionary
        if parameters is not None and isinstance(parameters, dict):
            parameters = json.dumps(parameters)
        
        # Create new model
        model = Model(
            name=name,
            provider=provider,
            base_model=base_model,
            is_finetuned=is_finetuned,
            model_path=model_path,
            description=description,
            parameters=parameters
        )
        
        db.add(model)
        db.commit()
        db.refresh(model)
        
        return {
            "id": model.id,
            "name": model.name,
            "provider": model.provider,
            "base_model": model.base_model,
            "is_finetuned": model.is_finetuned,
            "model_path": model.model_path,
            "description": model.description,
            "parameters": model.parameters_dict,
            "created_at": model.created_at.isoformat(),
            "updated_at": model.updated_at.isoformat()
        }
    
    finally:
        if close_db:
            db.close()


def update_model(
    model_id: int,
    name: Optional[str] = None,
    provider: Optional[str] = None,
    base_model: Optional[str] = None,
    is_finetuned: Optional[bool] = None,
    model_path: Optional[str] = None,
    description: Optional[str] = None,
    parameters: Optional[Union[Dict, str]] = None,
    db: Optional[Session] = None
) -> Optional[Dict]:
    """
    Update an existing model in the registry.
    
    Args:
        model_id: Model ID.
        name: New model name.
        provider: New model provider.
        base_model: New base model name.
        is_finetuned: New finetuned status.
        model_path: New model path.
        description: New model description.
        parameters: New model parameters.
        db: Optional database session.
        
    Returns:
        Updated model information dictionary or None if not found.
    """
    # Get database session if not provided
    close_db = False
    if db is None:
        db = next(get_db())
        close_db = True
    
    try:
        model = db.query(Model).filter(Model.id == model_id).first()
        
        if not model:
            return None
        
        # Update fields if provided
        if name is not None:
            model.name = name
        
        if provider is not None:
            model.provider = provider
        
        if base_model is not None:
            model.base_model = base_model
        
        if is_finetuned is not None:
            model.is_finetuned = is_finetuned
        
        if model_path is not None:
            model.model_path = model_path
        
        if description is not None:
            model.description = description
        
        if parameters is not None:
            if isinstance(parameters, dict):
                model.parameters = json.dumps(parameters)
            else:
                model.parameters = parameters
        
        db.commit()
        db.refresh(model)
        
        return {
            "id": model.id,
            "name": model.name,
            "provider": model.provider,
            "base_model": model.base_model,
            "is_finetuned": model.is_finetuned,
            "model_path": model.model_path,
            "description": model.description,
            "parameters": model.parameters_dict,
            "created_at": model.created_at.isoformat(),
            "updated_at": model.updated_at.isoformat()
        }
    
    finally:
        if close_db:
            db.close()


def delete_model(
    model_id: int,
    db: Optional[Session] = None
) -> bool:
    """
    Delete a model from the registry.
    
    Args:
        model_id: Model ID.
        db: Optional database session.
        
    Returns:
        True if successful, False otherwise.
    """
    # Get database session if not provided
    close_db = False
    if db is None:
        db = next(get_db())
        close_db = True
    
    try:
        model = db.query(Model).filter(Model.id == model_id).first()
        
        if not model:
            return False
        
        # Delete model
        db.delete(model)
        db.commit()
        
        return True
    
    finally:
        if close_db:
            db.close()


def discover_local_models(
    models_dir: Optional[str] = None,
    db: Optional[Session] = None
) -> List[Dict]:
    """
    Discover local models in the specified directory.
    
    Args:
        models_dir: Directory to search for models.
        db: Optional database session.
        
    Returns:
        List of discovered model information dictionaries.
    """
    if models_dir is None:
        models_dir = config.model.local_model_dir
    
    # Get database session if not provided
    close_db = False
    if db is None:
        db = next(get_db())
        close_db = True
    
    try:
        discovered_models = []
        
        # Scan directory for model folders
        for item in os.listdir(models_dir):
            item_path = os.path.join(models_dir, item)
            
            if os.path.isdir(item_path):
                # Check for model files
                has_model_files = any(
                    os.path.exists(os.path.join(item_path, file))
                    for file in ["config.json", "pytorch_model.bin", "model.safetensors"]
                )
                
                if has_model_files:
                    # Check if model is already registered
                    existing_model = db.query(Model).filter(
                        Model.name == item,
                        Model.provider == "local"
                    ).first()
                    
                    if not existing_model:
                        # Register new model
                        model_info = register_model(
                            name=item,
                            provider="local",
                            is_finetuned=True,
                            model_path=item_path,
                            description=f"Discovered local model: {item}",
                            db=db
                        )
                        
                        discovered_models.append(model_info)
                    else:
                        # Update existing model if path changed
                        if existing_model.model_path != item_path:
                            update_model(
                                model_id=existing_model.id,
                                model_path=item_path,
                                db=db
                            )
        
        return discovered_models
    
    finally:
        if close_db:
            db.close()


def initialize_default_models(db: Optional[Session] = None) -> None:
    """
    Initialize default models in the registry.
    
    Args:
        db: Optional database session.
    """
    # Get database session if not provided
    close_db = False
    if db is None:
        db = next(get_db())
        close_db = True
    
    try:
        # Check if we have models already
        existing_models = db.query(Model).count()
        
        if existing_models > 0:
            logger.info(f"Found {existing_models} existing models, skipping initialization")
            return
        
        logger.info("Initializing default models")
        
        # Add OpenAI models
        for model_name in config.model.openai_models:
            register_model(
                name=model_name,
                provider="openai",
                description=f"OpenAI {model_name} model",
                db=db
            )
        
        # Add Hugging Face models
        for model_name in config.model.huggingface_models:
            register_model(
                name=model_name,
                provider="huggingface",
                description=f"Hugging Face {model_name} model",
                db=db
            )
        
        # Discover local models
        discover_local_models(db=db)
        
        logger.info("Default models initialized")
    
    finally:
        if close_db:
            db.close()
