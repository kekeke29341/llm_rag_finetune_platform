"""
SQLAlchemy models for the database.
"""

import datetime
import json
from typing import Any, Dict, List, Optional

from sqlalchemy import (Boolean, Column, DateTime, Float, ForeignKey, Integer,
                        String, Text)
from sqlalchemy.ext.declarative import declared_attr
from sqlalchemy.orm import relationship

from app.backend.database import Base


class TimestampMixin:
    """Mixin to add created_at and updated_at timestamps."""
    
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    updated_at = Column(
        DateTime, 
        default=datetime.datetime.utcnow,
        onupdate=datetime.datetime.utcnow
    )


class Document(Base, TimestampMixin):
    """Document model for RAG system."""
    
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(255), nullable=False)
    source_path = Column(String(512), nullable=False)
    processed_path = Column(String(512), nullable=True)
    doc_type = Column(String(50), nullable=False)
    is_indexed = Column(Boolean, default=False)
    metadata = Column(Text, nullable=True)  # JSON string
    
    # Relationships
    search_queries = relationship("SearchQuery", back_populates="documents", secondary="search_document_link")
    
    @property
    def metadata_dict(self) -> Dict[str, Any]:
        """Convert metadata JSON string to dictionary."""
        if not self.metadata:
            return {}
        return json.loads(self.metadata)
    
    def __repr__(self) -> str:
        return f"<Document(id={self.id}, title='{self.title}', type='{self.doc_type}')>"


class Model(Base, TimestampMixin):
    """Model for tracking available LLM models."""
    
    __tablename__ = "models"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False, unique=True)
    provider = Column(String(50), nullable=False)  # openai, huggingface, local
    base_model = Column(String(255), nullable=True)  # For fine-tuned models
    is_finetuned = Column(Boolean, default=False)
    model_path = Column(String(512), nullable=True)  # For local models
    description = Column(Text, nullable=True)
    parameters = Column(Text, nullable=True)  # JSON string of model parameters
    
    # Relationships
    training_runs = relationship("ModelTrainingRun", back_populates="model")
    search_queries = relationship("SearchQuery", back_populates="model")
    
    @property
    def parameters_dict(self) -> Dict[str, Any]:
        """Convert parameters JSON string to dictionary."""
        if not self.parameters:
            return {}
        return json.loads(self.parameters)
    
    def __repr__(self) -> str:
        return f"<Model(id={self.id}, name='{self.name}', provider='{self.provider}')>"


class ModelTrainingRun(Base, TimestampMixin):
    """Model for tracking fine-tuning runs."""
    
    __tablename__ = "model_training_runs"
    
    id = Column(Integer, primary_key=True, index=True)
    model_id = Column(Integer, ForeignKey("models.id"), nullable=False)
    training_data_path = Column(String(512), nullable=False)
    validation_data_path = Column(String(512), nullable=True)
    output_model_path = Column(String(512), nullable=True)
    
    # Training parameters
    learning_rate = Column(Float, nullable=False)
    batch_size = Column(Integer, nullable=False)
    num_epochs = Column(Integer, nullable=False)
    use_peft = Column(Boolean, default=True)
    peft_method = Column(String(50), nullable=True)
    use_quantization = Column(Boolean, default=False)
    quantization_bits = Column(Integer, nullable=True)
    
    # Training metrics
    start_time = Column(DateTime, nullable=True)
    end_time = Column(DateTime, nullable=True)
    status = Column(String(50), default="pending")  # pending, running, completed, failed
    metrics = Column(Text, nullable=True)  # JSON string of evaluation metrics
    
    # Relationships
    model = relationship("Model", back_populates="training_runs")
    
    @property
    def metrics_dict(self) -> Dict[str, Any]:
        """Convert metrics JSON string to dictionary."""
        if not self.metrics:
            return {}
        return json.loads(self.metrics)
    
    @property
    def duration(self) -> Optional[float]:
        """Calculate training duration in seconds."""
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return None
    
    def __repr__(self) -> str:
        return f"<ModelTrainingRun(id={self.id}, model_id={self.model_id}, status='{self.status}')>"


class SearchQuery(Base, TimestampMixin):
    """Model for tracking search queries and results."""
    
    __tablename__ = "search_queries"
    
    id = Column(Integer, primary_key=True, index=True)
    query_text = Column(Text, nullable=False)
    model_id = Column(Integer, ForeignKey("models.id"), nullable=False)
    response_text = Column(Text, nullable=True)
    retrieval_time = Column(Float, nullable=True)  # Time for document retrieval in seconds
    generation_time = Column(Float, nullable=True)  # Time for response generation in seconds
    
    # Relationships
    model = relationship("Model", back_populates="search_queries")
    documents = relationship("Document", back_populates="search_queries", secondary="search_document_link")
    
    def __repr__(self) -> str:
        return f"<SearchQuery(id={self.id}, query='{self.query_text[:30]}...', model_id={self.model_id})>"


class SearchDocumentLink(Base):
    """Association table for search queries and retrieved documents."""
    
    __tablename__ = "search_document_link"
    
    search_query_id = Column(Integer, ForeignKey("search_queries.id"), primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.id"), primary_key=True)
    relevance_score = Column(Float, nullable=True)
    rank = Column(Integer, nullable=True)
