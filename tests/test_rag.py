"""
Tests for the RAG system.
"""

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from app.config import config
from app.rag.document_processor import process_document
from app.rag.embeddings import get_embeddings, get_single_embedding
from app.rag.indexer import get_document_index, index_document
from app.rag.retriever import retrieve_relevant_documents


class TestDocumentProcessor(unittest.TestCase):
    """Test document processing functionality."""
    
    def setUp(self):
        """Set up test environment."""
        self.temp_dir = tempfile.mkdtemp()
        config.rag.processed_data_dir = self.temp_dir
    
    def tearDown(self):
        """Clean up test environment."""
        # Remove temporary files
        for file in os.listdir(self.temp_dir):
            os.remove(os.path.join(self.temp_dir, file))
        os.rmdir(self.temp_dir)
    
    def test_process_text_document(self):
        """Test processing a text document."""
        # Create a temporary text file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Test document content")
            temp_file = f.name
        
        try:
            # Process the document
            processed_path = process_document(temp_file)
            
            # Check that split_text was called once
            mock_split_text.assert_called_once()
            
            # Check that the processed file exists
            self.assertTrue(os.path.exists(processed_path))
        
        finally:
            # Clean up
            if os.path.exists(temp_file):
                os.remove(temp_file)".txt", delete=False) as f:
            f.write("This is a test document.\nIt has multiple lines.\nThis is for testing the document processor.")
            temp_file = f.name
        
        try:
            # Process the document
            processed_path = process_document(temp_file)
            
            # Check that the processed file exists
            self.assertTrue(os.path.exists(processed_path))
            
            # Check that the processed file is in the correct directory
            self.assertTrue(processed_path.startswith(self.temp_dir))
            
            # Check that the processed file is a JSON file
            self.assertTrue(processed_path.endswith(".json"))
        
        finally:
            # Clean up
            if os.path.exists(temp_file):
                os.remove(temp_file)
    
    @patch("app.rag.document_processor.split_text")
    def test_document_chunking(self, mock_split_text):
        """Test document chunking."""
        # Mock the split_text function
        mock_chunks = [
            {"text": "Chunk 1", "metadata": {"chunk_index": 0}},
            {"text": "Chunk 2", "metadata": {"chunk_index": 1}},
        ]
        mock_split_text.return_value = mock_chunks
        
        # Create a temporary text file
        with tempfile.NamedTemporaryFile(mode="w", suffix=