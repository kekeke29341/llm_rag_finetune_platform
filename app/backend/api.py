"""
API server for the LLM RAG Fine-tuning Platform.
"""

import logging
import os
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import uvicorn
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.backend.database import get_db, init_db
from app.backend.models import (Document, Model, ModelTrainingRun, SearchQuery,
                              SearchDocumentLink)
from app.config import config
from app.models.base import get_model_instance
from app.models.finetune import start_training
from app.models.inference import generate_response
from app.rag.document_processor import process_document
from app.rag.indexer import index_document
from app.rag.retriever import retrieve_relevant_documents

logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title=config.app_name,
    description="API for LLM RAG Fine-tuning Platform",
    version=config.app_version,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allow all methods
    allow_headers=["*"],  # Allow all headers
)


# Pydantic models for API requests/responses
class DocumentResponse(BaseModel):
    id: int
    title: str
    doc_type: str
    is_indexed: bool
    created_at: datetime
    updated_at: datetime


class ModelResponse(BaseModel):
    id: int
    name: str
    provider: str
    base_model: Optional[str] = None
    is_finetuned: bool
    description: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class TrainingRunResponse(BaseModel):
    id: int
    model_id: int
    status: str
    learning_rate: float
    batch_size: int
    num_epochs: int
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    metrics: Optional[Dict[str, Any]] = None
    created_at: datetime
    updated_at: datetime


class SearchRequest(BaseModel):
    query: str
    model_id: int
    top_k: Optional[int] = Field(default=config.rag.top_k_retrieval)


class SearchResponse(BaseModel):
    id: int
    query: str
    response: str
    documents: List[Dict[str, Any]]
    retrieval_time: float
    generation_time: float
    created_at: datetime


class TrainingRequest(BaseModel):
    base_model_id: int
    training_data_path: str
    output_model_name: str
    learning_rate: Optional[float] = Field(default=config.training.default_learning_rate)
    batch_size: Optional[int] = Field(default=config.training.default_batch_size)
    num_epochs: Optional[int] = Field(default=config.training.default_num_epochs)
    use_peft: Optional[bool] = Field(default=config.training.use_peft)
    peft_method: Optional[str] = Field(default=config.training.peft_method)
    use_quantization: Optional[bool] = Field(default=config.training.use_quantization)
    quantization_bits: Optional[int] = Field(default=config.training.quantization_bits)


# API endpoints
@app.get("/", response_class=JSONResponse)
async def root() -> Dict[str, Any]:
    """Root endpoint."""
    return {
        "name": config.app_name,
        "version": config.app_version,
        "description": "API server for LLM RAG Fine-tuning Platform",
    }


@app.get("/documents", response_model=List[DocumentResponse])
async def get_documents(
    db: Session = Depends(get_db)
) -> List[Document]:
    """Get all documents."""
    return db.query(Document).all()


@app.post("/documents/upload", response_model=DocumentResponse)
async def upload_document(
    file: UploadFile = File(...),
    process: bool = Form(True),
    index: bool = Form(False),
    db: Session = Depends(get_db)
) -> Document:
    """Upload a document."""
    # Check file extension
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in config.rag.supported_document_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported types: {config.rag.supported_document_types}"
        )
    
    # Save file to raw data directory
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    safe_filename = f"{timestamp}_{file.filename.replace(' ', '_')}"
    file_path = os.path.join(config.rag.raw_data_dir, safe_filename)
    
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())
    
    # Create document record
    document = Document(
        title=file.filename,
        source_path=file_path,
        doc_type=file_ext,
        is_indexed=False,
        metadata="{}"
    )
    
    db.add(document)
    db.commit()
    db.refresh(document)
    
    # Process and index if requested
    if process:
        try:
            processed_path = process_document(document.source_path)
            document.processed_path = processed_path
            db.commit()
            
            if index:
                index_document(document.id, document.processed_path)
                document.is_indexed = True
                db.commit()
        except Exception as e:
            logger.exception("Error processing document: %s", e)
            raise HTTPException(
                status_code=500,
                detail=f"Error processing document: {str(e)}"
            )
    
    return document


@app.post("/documents/{document_id}/process", response_model=DocumentResponse)
async def process_document_endpoint(
    document_id: int,
    db: Session = Depends(get_db)
) -> Document:
    """Process a document."""
    document = db.query(Document).filter(Document.id == document_id).first()
    if not document:
        raise HTTPException(
            status_code=404,
            detail=f"Document with ID {document_id} not found"
        )
    
    try:
        processed_path = process_document(document.source_path)
        document.processed_path = processed_path
        db.commit()
    except Exception as e:
        logger.exception("Error processing document: %s", e)
        raise HTTPException(
            status_code=500,
            detail=f"Error processing document: {str(e)}"
        )
    
    return document


@app.post("/documents/{document_id}/index", response_model=DocumentResponse)
async def index_document_endpoint(
    document_id: int,
    db: Session = Depends(get_db)
) -> Document:
    """Index a document."""
    document = db.query(Document).filter(Document.id == document_id).first()
    if not document:
        raise HTTPException(
            status_code=404,
            detail=f"Document with ID {document_id} not found"
        )
    
    if not document.processed_path:
        raise HTTPException(
            status_code=400,
            detail=f"Document with ID {document_id} has not been processed yet"
        )
    
    try:
        index_document(document.id, document.processed_path)
        document.is_indexed = True
        db.commit()
    except Exception as e:
        logger.exception("Error indexing document: %s", e)
        raise HTTPException(
            status_code=500,
            detail=f"Error indexing document: {str(e)}"
        )
    
    return document


@app.get("/models", response_model=List[ModelResponse])
async def get_models(
    db: Session = Depends(get_db)
) -> List[Model]:
    """Get all models."""
    return db.query(Model).all()


@app.post("/models/register", response_model=ModelResponse)
async def register_model(
    name: str = Form(...),
    provider: str = Form(...),
    base_model: Optional[str] = Form(None),
    is_finetuned: bool = Form(False),
    model_path: Optional[str] = Form(None),
    description: Optional[str] = Form(None),
    db: Session = Depends(get_db)
) -> Model:
    """Register a new model."""
    # Check if model with same name already exists
    existing_model = db.query(Model).filter(Model.name == name).first()
    if existing_model:
        raise HTTPException(
            status_code=400,
            detail=f"Model with name '{name}' already exists"
        )
    
    # Create model record
    model = Model(
        name=name,
        provider=provider,
        base_model=base_model,
        is_finetuned=is_finetuned,
        model_path=model_path,
        description=description,
        parameters="{}"
    )
    
    db.add(model)
    db.commit()
    db.refresh(model)
    
    return model


@app.get("/training/runs", response_model=List[TrainingRunResponse])
async def get_training_runs(
    model_id: Optional[int] = None,
    db: Session = Depends(get_db)
) -> List[ModelTrainingRun]:
    """Get all training runs."""
    query = db.query(ModelTrainingRun)
    if model_id:
        query = query.filter(ModelTrainingRun.model_id == model_id)
    
    return query.all()


@app.post("/training/start", response_model=TrainingRunResponse)
async def start_training_run(
    request: TrainingRequest,
    db: Session = Depends(get_db)
) -> ModelTrainingRun:
    """Start a new training run."""
    # Check if base model exists
    base_model = db.query(Model).filter(Model.id == request.base_model_id).first()
    if not base_model:
        raise HTTPException(
            status_code=404,
            detail=f"Base model with ID {request.base_model_id} not found"
        )
    
    # Create a new model entry for the fine-tuned model
    finetuned_model = Model(
        name=request.output_model_name,
        provider="local",
        base_model=base_model.name,
        is_finetuned=True,
        model_path=None,  # Will be updated after training
        description=f"Fine-tuned version of {base_model.name}",
        parameters="{}"
    )
    
    db.add(finetuned_model)
    db.commit()
    db.refresh(finetuned_model)
    
    # Create a new training run
    training_run = ModelTrainingRun(
        model_id=finetuned_model.id,
        training_data_path=request.training_data_path,
        learning_rate=request.learning_rate,
        batch_size=request.batch_size,
        num_epochs=request.num_epochs,
        use_peft=request.use_peft,
        peft_method=request.peft_method,
        use_quantization=request.use_quantization,
        quantization_bits=request.quantization_bits,
        status="pending"
    )
    
    db.add(training_run)
    db.commit()
    db.refresh(training_run)
    
    # Start training in a separate thread
    threading.Thread(
        target=start_training,
        args=(training_run.id, base_model.id, finetuned_model.id)
    ).start()
    
    return training_run


@app.post("/search", response_model=SearchResponse)
async def search(
    request: SearchRequest,
    db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """Search using RAG."""
    # Check if model exists
    model = db.query(Model).filter(Model.id == request.model_id).first()
    if not model:
        raise HTTPException(
            status_code=404,
            detail=f"Model with ID {request.model_id} not found"
        )
    
    try:
        # Retrieve relevant documents
        retrieval_start = datetime.now()
        retrieved_docs = retrieve_relevant_documents(
            request.query, top_k=request.top_k
        )
        retrieval_time = (datetime.now() - retrieval_start).total_seconds()
        
        # Generate response
        generation_start = datetime.now()
        model_instance = get_model_instance(model)
        response = generate_response(
            model_instance, request.query, retrieved_docs
        )
        generation_time = (datetime.now() - generation_start).total_seconds()
        
        # Create search query record
        search_query = SearchQuery(
            query_text=request.query,
            model_id=model.id,
            response_text=response,
            retrieval_time=retrieval_time,
            generation_time=generation_time
        )
        
        db.add(search_query)
        db.commit()
        db.refresh(search_query)
        
        # Link retrieved documents
        for idx, doc in enumerate(retrieved_docs):
            document = db.query(Document).filter(Document.id == doc["id"]).first()
            if document:
                link = SearchDocumentLink(
                    search_query_id=search_query.id,
                    document_id=document.id,
                    relevance_score=doc.get("score", 0.0),
                    rank=idx + 1
                )
                db.add(link)
        
        db.commit()
        
        # Prepare response
        document_list = [
            {
                "id": doc["id"],
                "title": doc.get("title", ""),
                "content": doc.get("content", ""),
                "score": doc.get("score", 0.0)
            }
            for doc in retrieved_docs
        ]
        
        return {
            "id": search_query.id,
            "query": search_query.query_text,
            "response": search_query.response_text,
            "documents": document_list,
            "retrieval_time": retrieval_time,
            "generation_time": generation_time,
            "created_at": search_query.created_at
        }
    
    except Exception as e:
        logger.exception("Error during search: %s", e)
        raise HTTPException(
            status_code=500,
            detail=f"Error during search: {str(e)}"
        )


@app.on_event("startup")
async def startup_event() -> None:
    """Initialize the database on startup."""
    init_db()


def start_api_server(port: int = config.api_port) -> None:
    """Start the API server."""
    logger.info(f"Starting API server on port {port}")
    
    # Run in a separate thread
    threading.Thread(
        target=uvicorn.run,
        kwargs={
            "app": app,
            "host": "0.0.0.0",
            "port": port,
            "log_level": "info",
        },
        daemon=True,
    ).start()
