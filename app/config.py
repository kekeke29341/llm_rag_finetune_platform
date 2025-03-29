"""
Configuration module for the LLM RAG Finetune Platform.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Union

from dotenv import load_dotenv
from pydantic import BaseSettings, Field

# Load environment variables from .env file
load_dotenv()

# Get the project root directory
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data"


class ModelConfig(BaseSettings):
    """Configuration for LLM models."""
    
    # Available model providers
    available_providers: List[str] = ["openai", "huggingface", "local"]
    
    # OpenAI settings
    openai_api_key: Optional[str] = Field(default=os.getenv("OPENAI_API_KEY"))
    openai_models: List[str] = [
        "gpt-3.5-turbo", 
        "gpt-4",
        "gpt-4-turbo"
    ]
    
    # Hugging Face settings
    huggingface_token: Optional[str] = Field(default=os.getenv("HUGGINGFACE_TOKEN"))
    huggingface_models: List[str] = [
        "google/flan-t5-base",
        "google/flan-t5-large",
        "google/flan-t5-xl",
        "meta-llama/Llama-2-7b-hf",
        "meta-llama/Llama-2-13b-hf",
        "tiiuae/falcon-7b",
        "mistralai/Mistral-7B-v0.1",
    ]
    
    # Local model paths
    local_model_dir: Path = DATA_DIR / "fine_tuned_models"
    
    # Get available fine-tuned models
    @property
    def available_finetuned_models(self) -> List[str]:
        if not self.local_model_dir.exists():
            return []
        
        return [
            model.name 
            for model in self.local_model_dir.iterdir() 
            if model.is_dir()
        ]
    
    # Model max sequence lengths
    model_max_lengths: Dict[str, int] = {
        "gpt-3.5-turbo": 4096,
        "gpt-4": 8192,
        "gpt-4-turbo": 128000,
        "google/flan-t5-base": 512,
        "google/flan-t5-large": 512,
        "google/flan-t5-xl": 512,
        "meta-llama/Llama-2-7b-hf": 4096,
        "meta-llama/Llama-2-13b-hf": 4096,
        "tiiuae/falcon-7b": 2048,
        "mistralai/Mistral-7B-v0.1": 8192,
    }


class RAGConfig(BaseSettings):
    """Configuration for RAG components."""
    
    # Embedding model settings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cuda" if os.getenv("USE_CUDA", "False").lower() == "true" else "cpu"
    embedding_dimension: int = 384  # for all-MiniLM-L6-v2
    
    # Vector store settings
    vector_store_type: str = "faiss"  # Options: faiss, chromadb
    vector_store_path: Path = DATA_DIR / "embeddings"
    
    # Retrieval settings
    top_k_retrieval: int = 5
    similarity_threshold: float = 0.7
    
    # Document processing
    chunk_size: int = 500
    chunk_overlap: int = 50
    supported_document_types: List[str] = [
        ".txt", ".pdf", ".docx", ".md", ".csv", ".json"
    ]
    
    # Raw and processed data paths
    raw_data_dir: Path = DATA_DIR / "raw"
    processed_data_dir: Path = DATA_DIR / "processed"


class TrainingConfig(BaseSettings):
    """Configuration for model training and fine-tuning."""
    
    # Training device
    device: str = "cuda" if os.getenv("USE_CUDA", "False").lower() == "true" else "cpu"
    
    # Default training hyperparameters
    default_learning_rate: float = 2e-5
    default_num_epochs: int = 3
    default_batch_size: int = 8
    default_weight_decay: float = 0.01
    
    # PEFT settings (Parameter-Efficient Fine-Tuning)
    use_peft: bool = True
    peft_method: str = "lora"  # Options: lora, prefix, prompt
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    
    # Quantization settings
    use_quantization: bool = True
    quantization_bits: int = 8  # Options: 4, 8
    
    # Evaluation metrics
    evaluation_metrics: List[str] = [
        "accuracy", "f1", "precision", "recall", "rouge", "bleu"
    ]
    
    # Training data split
    train_test_split: float = 0.8
    validation_split: float = 0.1
    
    # Tracking
    use_wandb: bool = False
    wandb_api_key: Optional[str] = Field(default=os.getenv("WANDB_API_KEY"))
    wandb_project: str = "llm-rag-finetune"


class DatabaseConfig(BaseSettings):
    """Configuration for database."""
    
    db_url: str = Field(
        default=os.getenv(
            "DATABASE_URL", 
            f"sqlite:///{ROOT_DIR}/data/app.db"
        )
    )
    echo_sql: bool = False


class AppConfig(BaseSettings):
    """Main application configuration."""
    
    # Application metadata
    app_name: str = "LLM RAG Fine-tuning Platform"
    app_version: str = "0.1.0"
    debug: bool = os.getenv("DEBUG", "False").lower() == "true"
    
    # Component configs
    model: ModelConfig = ModelConfig()
    rag: RAGConfig = RAGConfig()
    training: TrainingConfig = TrainingConfig()
    database: DatabaseConfig = DatabaseConfig()
    
    # API settings
    api_port: int = int(os.getenv("API_PORT", "8000"))
    frontend_port: int = int(os.getenv("FRONTEND_PORT", "8501"))
    
    # Ensure all directories exist
    def create_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        directories = [
            self.rag.raw_data_dir,
            self.rag.processed_data_dir,
            self.rag.vector_store_path,
            self.model.local_model_dir,
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


# Create and export the config instance
config = AppConfig()
config.create_directories()
