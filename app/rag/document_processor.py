"""
Document processor for the RAG system.
"""

import csv
import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from langchain.text_splitter import RecursiveCharacterTextSplitter

from app.config import config

logger = logging.getLogger(__name__)


def process_document(
    file_path: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None
) -> str:
    """
    Process a document into chunks for indexing.
    
    Args:
        file_path: Path to the document.
        output_dir: Directory to save processed document.
        
    Returns:
        Path to the processed document.
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Document not found at {file_path}")
    
    # Get output directory
    if output_dir is None:
        output_dir = config.rag.processed_data_dir
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Read content based on file type
    file_extension = file_path.suffix.lower()
    
    try:
        if file_extension == ".txt":
            chunks = process_text_file(file_path)
        elif file_extension == ".pdf":
            chunks = process_pdf_file(file_path)
        elif file_extension == ".docx":
            chunks = process_docx_file(file_path)
        elif file_extension == ".md":
            chunks = process_markdown_file(file_path)
        elif file_extension == ".csv":
            chunks = process_csv_file(file_path)
        elif file_extension == ".json":
            chunks = process_json_file(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_extension}")
        
        # Save processed chunks
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        output_file = output_dir / f"processed_{timestamp}_{file_path.name}.json"
        
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump({
                "source": str(file_path),
                "chunks": chunks
            }, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Processed document saved to {output_file}")
        
        return str(output_file)
    
    except Exception as e:
        logger.exception(f"Error processing document {file_path}: {e}")
        raise


def load_processed_document(file_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    Load a processed document.
    
    Args:
        file_path: Path to the processed document.
        
    Returns:
        List of document chunks.
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Processed document not found at {file_path}")
    
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        return data.get("chunks", [])
    
    except Exception as e:
        logger.exception(f"Error loading processed document {file_path}: {e}")
        raise


def split_text(
    text: str,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Split text into chunks.
    
    Args:
        text: Text to split.
        chunk_size: Size of each chunk.
        chunk_overlap: Overlap between chunks.
        
    Returns:
        List of text chunks with metadata.
    """
    if chunk_size is None:
        chunk_size = config.rag.chunk_size
    
    if chunk_overlap is None:
        chunk_overlap = config.rag.chunk_overlap
    
    # Use RecursiveCharacterTextSplitter for smart splitting
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    
    split_texts = splitter.split_text(text)
    
    # Create chunks with metadata
    chunks = []
    
    for i, text in enumerate(split_texts):
        chunks.append({
            "text": text.strip(),
            "metadata": {
                "chunk_index": i,
                "char_count": len(text),
                "word_count": len(text.split())
            }
        })
    
    return chunks


def process_text_file(file_path: Path) -> List[Dict[str, Any]]:
    """
    Process a plain text file.
    
    Args:
        file_path: Path to the text file.
        
    Returns:
        List of text chunks with metadata.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    
    # Add file metadata
    file_metadata = {
        "source": str(file_path),
        "filename": file_path.name,
        "filetype": "text",
        "filesize": os.path.getsize(file_path),
        "last_modified": datetime.fromtimestamp(os.path.getmtime(file_path)).isoformat()
    }
    
    # Split into chunks
    chunks = split_text(text)
    
    # Add file metadata to each chunk
    for chunk in chunks:
        chunk["metadata"].update(file_metadata)
    
    return chunks


def process_pdf_file(file_path: Path) -> List[Dict[str, Any]]:
    """
    Process a PDF file.
    
    Args:
        file_path: Path to the PDF file.
        
    Returns:
        List of text chunks with metadata.
    """
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        raise ImportError("PyPDF2 is required for processing PDF files. Install it with 'pip install PyPDF2'.")
    
    # Open the PDF
    pdf = PdfReader(str(file_path))
    
    # Extract text from all pages
    text = ""
    for page in pdf.pages:
        text += page.extract_text() + "\n\n"
    
    # Add file metadata
    file_metadata = {
        "source": str(file_path),
        "filename": file_path.name,
        "filetype": "pdf",
        "filesize": os.path.getsize(file_path),
        "page_count": len(pdf.pages),
        "last_modified": datetime.fromtimestamp(os.path.getmtime(file_path)).isoformat()
    }
    
    # Split into chunks
    chunks = split_text(text)
    
    # Add file metadata to each chunk
    for chunk in chunks:
        chunk["metadata"].update(file_metadata)
    
    return chunks