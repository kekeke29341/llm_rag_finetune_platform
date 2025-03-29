"""
Base model classes for the LLM system.
"""

import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union

import torch
from sqlalchemy.orm import Session

from app.backend.database import get_db
from app.config import config

logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """Abstract base class for all LLM models."""
    
    def __init__(self, model_id: int, model_info: Optional[Dict] = None):
        """
        Initialize the base model.
        
        Args:
            model_id: ID of the model in the database.
            model_info: Optional model information.
        """
        self.model_id = model_id
        
        # Get model info from database if not provided
        if model_info is None:
            with next(get_db()) as db:
                from app.backend.models import Model
                
                model_db = db.query(Model).filter(Model.id == model_id).first()
                
                if model_db is None:
                    raise ValueError(f"Model with ID {model_id} not found")
                
                self.model_name = model_db.name
                self.provider = model_db.provider
                self.is_finetuned = model_db.is_finetuned
                self.base_model = model_db.base_model
                self.model_path = model_db.model_path
                self.parameters = model_db.parameters_dict
        else:
            self.model_name = model_info.get("name", "Unknown")
            self.provider = model_info.get("provider", "Unknown")
            self.is_finetuned = model_info.get("is_finetuned", False)
            self.base_model = model_info.get("base_model")
            self.model_path = model_info.get("model_path")
            self.parameters = model_info.get("parameters", {})
        
        # Initialize model-specific attributes
        self._model = None
        self._tokenizer = None
    
    @abstractmethod
    def load(self) -> None:
        """Load the model and tokenizer."""
        pass
    
    @abstractmethod
    def generate(
        self, 
        prompt: str,
        max_length: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        **kwargs: Any
    ) -> str:
        """
        Generate text from a prompt.
        
        Args:
            prompt: Input prompt.
            max_length: Maximum length of generated text.
            temperature: Sampling temperature.
            top_p: Nucleus sampling parameter.
            **kwargs: Additional model-specific parameters.
            
        Returns:
            Generated text.
        """
        pass
    
    def generate_with_context(
        self,
        prompt: str,
        context: List[Dict],
        max_length: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        **kwargs: Any
    ) -> str:
        """
        Generate text from a prompt with context.
        
        Args:
            prompt: Input prompt.
            context: List of context documents.
            max_length: Maximum length of generated text.
            temperature: Sampling temperature.
            top_p: Nucleus sampling parameter.
            **kwargs: Additional model-specific parameters.
            
        Returns:
            Generated text.
        """
        # Format context
        formatted_context = self._format_context(context)
        
        # Create RAG prompt
        rag_prompt = f"""
        Context information:
        {formatted_context}
        
        Based on the context information, please answer the following question:
        {prompt}
        """
        
        # Generate response
        return self.generate(
            rag_prompt, 
            max_length=max_length,
            temperature=temperature,
            top_p=top_p,
            **kwargs
        )
    
    def _format_context(self, context: List[Dict]) -> str:
        """
        Format context documents for the prompt.
        
        Args:
            context: List of context documents.
            
        Returns:
            Formatted context string.
        """
        if not context:
            return "No relevant context found."
        
        formatted_docs = []
        
        for i, doc in enumerate(context):
            content = doc.get("content", "").strip()
            title = doc.get("title", f"Document {i+1}")
            
            formatted_docs.append(f"[{i+1}] {title}:\n{content}")
        
        return "\n\n".join(formatted_docs)
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(id={self.model_id}, name='{self.model_name}', provider='{self.provider}')"


class HuggingFaceModel(BaseModel):
    """Model class for Hugging Face transformers models."""
    
    def load(self) -> None:
        """Load the model and tokenizer."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            logger.info(f"Loading HuggingFace model: {self.model_name}")
            
            # Determine device
            device = "cuda" if torch.cuda.is_available() and config.training.device == "cuda" else "cpu"
            
            # For fine-tuned models, load from local path
            if self.is_finetuned and self.model_path:
                model_path = self.model_path
            else:
                model_path = self.model_name
            
            # Load tokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(model_path)
            
            # Load model
            self._model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map=device if device == "cuda" else None,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32
            )
            
            if device == "cpu":
                self._model.to(device)
            
            logger.info(f"Model loaded on {device}")
        
        except Exception as e:
            logger.exception(f"Error loading HuggingFace model: {e}")
            raise
    
    def generate(
        self, 
        prompt: str,
        max_length: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        **kwargs: Any
    ) -> str:
        """Generate text from a prompt."""
        # Load model if not loaded
        if self._model is None or self._tokenizer is None:
            self.load()
        
        # Set defaults
        if max_length is None:
            max_length = 512
        
        if temperature is None:
            temperature = 0.7
        
        if top_p is None:
            top_p = 0.9
        
        try:
            # Tokenize input
            inputs = self._tokenizer(prompt, return_tensors="pt")
            
            # Move to model device
            device = next(self._model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Generate
            outputs = self._model.generate(
                **inputs,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
                pad_token_id=self._tokenizer.eos_token_id,
                **kwargs
            )
            
            # Decode and return
            response = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Remove the prompt from the response
            if response.startswith(prompt):
                response = response[len(prompt):]
            
            return response.strip()
        
        except Exception as e:
            logger.exception(f"Error generating text: {e}")
            return f"Error generating text: {str(e)}"


class OpenAIModel(BaseModel):
    """Model class for OpenAI API models."""
    
    def load(self) -> None:
        """Load the OpenAI API client."""
        try:
            import openai
            
            # Set API key
            openai.api_key = config.model.openai_api_key
            
            if not openai.api_key:
                raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")
            
            # Set client for model
            self._model = openai.ChatCompletion
            
            logger.info(f"OpenAI API client initialized for model: {self.model_name}")
        
        except ImportError:
            logger.exception("OpenAI package not installed. Install with 'pip install openai'.")
            raise
        except Exception as e:
            logger.exception(f"Error initializing OpenAI API client: {e}")
            raise
    
    def generate(
        self, 
        prompt: str,
        max_length: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        **kwargs: Any
    ) -> str:
        """Generate text from a prompt."""
        # Load client if not loaded
        if self._model is None:
            self.load()
        
        # Set defaults
        if max_length is None:
            max_length = 1024
        
        if temperature is None:
            temperature = 0.7
        
        if top_p is None:
            top_p = 0.9
        
        try:
            # Create message
            messages = [{"role": "user", "content": prompt}]
            
            # Generate completion
            response = self._model.create(
                model=self.model_name,
                messages=messages,
                max_tokens=max_length,
                temperature=temperature,
                top_p=top_p,
                **kwargs
            )
            
            # Extract response text
            return response.choices[0].message.content.strip()
        
        except Exception as e:
            logger.exception(f"Error generating text with OpenAI: {e}")
            return f"Error generating text: {str(e)}"


class LocalModel(BaseModel):
    """Model class for locally stored fine-tuned models."""
    
    def load(self) -> None:
        """Load the local model and tokenizer."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            
            if not self.model_path:
                raise ValueError(f"Model path not found for local model: {self.model_name}")
            
            logger.info(f"Loading local model from: {self.model_path}")
            
            # Determine device
            device = "cuda" if torch.cuda.is_available() and config.training.device == "cuda" else "cpu"
            
            # Load quantized model if available
            model_path = self.model_path
            quantized_path = os.path.join(model_path, "quantized")
            
            if os.path.exists(quantized_path):
                logger.info(f"Loading quantized model from: {quantized_path}")
                model_path = quantized_path
            
            # Load tokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(model_path)
            
            # Load model
            try:
                # First try loading with PEFT
                from peft import PeftModel, PeftConfig
                
                peft_config_path = os.path.join(model_path, "adapter_config.json")
                
                if os.path.exists(peft_config_path):
                    logger.info("Loading model with PEFT adapter")
                    
                    # Get base model
                    base_model_path = self.base_model
                    
                    # Load base model
                    base_model = AutoModelForCausalLM.from_pretrained(
                        base_model_path,
                        device_map=device if device == "cuda" else None,
                        torch_dtype=torch.float16 if device == "cuda" else torch.float32
                    )
                    
                    # Load PEFT adapter
                    self._model = PeftModel.from_pretrained(
                        base_model,
                        model_path,
                        torch_dtype=torch.float16 if device == "cuda" else torch.float32
                    )
                else:
                    # Load regular model
                    self._model = AutoModelForCausalLM.from_pretrained(
                        model_path,
                        device_map=device if device == "cuda" else None,
                        torch_dtype=torch.float16 if device == "cuda" else torch.float32
                    )
            except ImportError:
                # Fall back to regular loading
                self._model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    device_map=device if device == "cuda" else None,
                    torch_dtype=torch.float16 if device == "cuda" else torch.float32
                )
            
            if device == "cpu":
                self._model.to(device)
            
            logger.info(f"Local model loaded on {device}")
        
        except Exception as e:
            logger.exception(f"Error loading local model: {e}")
            raise
    
    def generate(
        self, 
        prompt: str,
        max_length: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        **kwargs: Any
    ) -> str:
        """Generate text from a prompt."""
        # Use the same implementation as HuggingFaceModel
        # Load model if not loaded
        if self._model is None or self._tokenizer is None:
            self.load()
        
        # Set defaults
        if max_length is None:
            max_length = 512
        
        if temperature is None:
            temperature = 0.7
        
        if top_p is None:
            top_p = 0.9
        
        try:
            # Tokenize input
            inputs = self._tokenizer(prompt, return_tensors="pt")
            
            # Move to model device
            device = next(self._model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            # Generate
            outputs = self._model.generate(
                **inputs,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
                pad_token_id=self._tokenizer.eos_token_id,
                **kwargs
            )
            
            # Decode and return
            response = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Remove the prompt from the response
            if response.startswith(prompt):
                response = response[len(prompt):]
            
            return response.strip()
        
        except Exception as e:
            logger.exception(f"Error generating text: {e}")
            return f"Error generating text: {str(e)}"


def get_model_instance(
    model_info: Union[int, Dict],
    db: Optional[Session] = None
) -> BaseModel:
    """
    Get a model instance based on model ID or info.
    
    Args:
        model_info: Model ID or model information.
        db: Optional database session.
        
    Returns:
        Model instance.
    """
    # Get database session if not provided
    close_db = False
    if db is None and isinstance(model_info, int):
        db = next(get_db())
        close_db = True
    
    try:
        if isinstance(model_info, int):
            # Get model info from database
            from app.backend.models import Model
            
            model_id = model_info
            model_db = db.query(Model).filter(Model.id == model_id).first()
            
            if model_db is None:
                raise ValueError(f"Model with ID {model_id} not found")
            
            provider = model_db.provider
            model_info = {
                "id": model_db.id,
                "name": model_db.name,
                "provider": provider,
                "is_finetuned": model_db.is_finetuned,
                "base_model": model_db.base_model,
                "model_path": model_db.model_path,
                "parameters": model_db.parameters_dict
            }
        else:
            # Use provided model info
            provider = model_info.get("provider", "").lower()
            model_id = model_info.get("id")
        
        # Create appropriate model instance
        if provider == "openai":
            return OpenAIModel(model_id, model_info)
        elif provider == "huggingface":
            return HuggingFaceModel(model_id, model_info)
        elif provider == "local":
            return LocalModel(model_id, model_info)
        else:
            raise ValueError(f"Unsupported model provider: {provider}")
    
    finally:
        if close_db and db:
            db.close()