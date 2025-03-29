"""
Tests for the model functionality.
"""

import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from app.config import config
from app.models.base import BaseModel, get_model_instance
from app.models.finetune import start_training
from app.models.inference import generate_response
from app.models.model_registry import (
    register_model,
    get_model_by_id,
    list_available_models,
    update_model,
    delete_model
)


class TestBaseModel(unittest.TestCase):
    """Test base model functionality."""
    
    @patch("app.backend.database.get_db")
    def test_get_model_instance(self, mock_get_db):
        """Test getting a model instance."""
        # Mock database session
        mock_db = MagicMock()
        mock_model = MagicMock()
        mock_model.id = 1
        mock_model.name = "gpt-3.5-turbo"
        mock_model.provider = "openai"
        mock_model.is_finetuned = False
        mock_model.base_model = None
        mock_model.model_path = None
        mock_model.parameters_dict = {}
        mock_db.query().filter().first.return_value = mock_model
        mock_get_db.return_value.__enter__.return_value = mock_db
        
        # Get model instance
        with patch("app.models.base.OpenAIModel") as mock_openai_model:
            instance = mock_openai_model.return_value
            model = get_model_instance(1)
            
            # Check that we got the right model type
            self.assertEqual(model, instance)
            mock_openai_model.assert_called_once()
    
    def test_format_context(self):
        """Test formatting context for prompts."""
        # Create a mock model
        mock_model = MagicMock(spec=BaseModel)
        mock_model._format_context = BaseModel._format_context.__get__(mock_model)
        
        # Test with empty context
        context = []
        formatted = mock_model._format_context(context)
        self.assertEqual(formatted, "No relevant context found.")
        
        # Test with context
        context = [
            {"content": "Content 1", "title": "Document 1"},
            {"content": "Content 2", "title": "Document 2"}
        ]
        formatted = mock_model._format_context(context)
        self.assertIn("Document 1", formatted)
        self.assertIn("Content 1", formatted)
        self.assertIn("Document 2", formatted)
        self.assertIn("Content 2", formatted)


class TestModelRegistry(unittest.TestCase):
    """Test model registry functionality."""
    
    @patch("app.backend.database.get_db")
    def test_register_model(self, mock_get_db):
        """Test registering a model."""
        # Mock database session
        mock_db = MagicMock()
        mock_db.query().filter().first.return_value = None
        mock_get_db.return_value.__enter__.return_value = mock_db
        
        # Register a model
        model_info = register_model(
            name="test-model",
            provider="huggingface",
            description="Test model"
        )
        
        # Check that the model was added to the database
        mock_db.add.assert_called_once()
        mock_db.commit.assert_called_once()
        
        # Check that we got back model info
        self.assertEqual(model_info["name"], "test-model")
        self.assertEqual(model_info["provider"], "huggingface")
        self.assertEqual(model_info["description"], "Test model")
    
    @patch("app.backend.database.get_db")
    def test_get_model_by_id(self, mock_get_db):
        """Test getting a model by ID."""
        # Mock database session
        mock_db = MagicMock()
        mock_model = MagicMock()
        mock_model.id = 1
        mock_model.name = "test-model"
        mock_model.provider = "huggingface"
        mock_model.is_finetuned = False
        mock_model.base_model = None
        mock_model.model_path = None
        mock_model.description = "Test model"
        mock_model.parameters_dict = {}
        mock_model.created_at.isoformat.return_value = "2023-01-01T00:00:00"
        mock_model.updated_at.isoformat.return_value = "2023-01-01T00:00:00"
        mock_db.query().filter().first.return_value = mock_model
        mock_get_db.return_value.__enter__.return_value = mock_db
        
        # Get model by ID
        model_info = get_model_by_id(1)
        
        # Check that we got the right model
        self.assertEqual(model_info["id"], 1)
        self.assertEqual(model_info["name"], "test-model")
        self.assertEqual(model_info["provider"], "huggingface")
    
    @patch("app.backend.database.get_db")
    def test_list_available_models(self, mock_get_db):
        """Test listing available models."""
        # Mock database session
        mock_db = MagicMock()
        mock_model1 = MagicMock()
        mock_model1.id = 1
        mock_model1.name = "model1"
        mock_model1.provider = "huggingface"
        mock_model1.is_finetuned = False
        mock_model1.base_model = None
        mock_model1.model_path = None
        mock_model1.description = "Model 1"
        mock_model1.parameters_dict = {}
        mock_model1.created_at.isoformat.return_value = "2023-01-01T00:00:00"
        mock_model1.updated_at.isoformat.return_value = "2023-01-01T00:00:00"
        
        mock_model2 = MagicMock()
        mock_model2.id = 2
        mock_model2.name = "model2"
        mock_model2.provider = "openai"
        mock_model2.is_finetuned = False
        mock_model2.base_model = None
        mock_model2.model_path = None
        mock_model2.description = "Model 2"
        mock_model2.parameters_dict = {}
        mock_model2.created_at.isoformat.return_value = "2023-01-01T00:00:00"
        mock_model2.updated_at.isoformat.return_value = "2023-01-01T00:00:00"
        
        mock_db.query().all.return_value = [mock_model1, mock_model2]
        mock_get_db.return_value.__enter__.return_value = mock_db
        
        # List available models
        models = list_available_models()
        
        # Check that we got the right models
        self.assertEqual(len(models), 2)
        self.assertEqual(models[0]["id"], 1)
        self.assertEqual(models[0]["name"], "model1")
        self.assertEqual(models[1]["id"], 2)
        self.assertEqual(models[1]["name"], "model2")
    
    @patch("app.backend.database.get_db")
    def test_update_model(self, mock_get_db):
        """Test updating a model."""
        # Mock database session
        mock_db = MagicMock()
        mock_model = MagicMock()
        mock_model.id = 1
        mock_model.name = "test-model"
        mock_model.provider = "huggingface"
        mock_model.is_finetuned = False
        mock_model.base_model = None
        mock_model.model_path = None
        mock_model.description = "Test model"
        mock_model.parameters_dict = {}
        mock_model.created_at.isoformat.return_value = "2023-01-01T00:00:00"
        mock_model.updated_at.isoformat.return_value = "2023-01-01T00:00:00"
        mock_db.query().filter().first.return_value = mock_model
        mock_get_db.return_value.__enter__.return_value = mock_db
        
        # Update model
        updated_info = update_model(
            model_id=1,
            description="Updated description"
        )
        
        # Check that the model was updated
        self.assertEqual(mock_model.description, "Updated description")
        mock_db.commit.assert_called_once()
        
        # Check that we got updated info
        self.assertEqual(updated_info["id"], 1)
        self.assertEqual(updated_info["description"], "Updated description")
    
    @patch("app.backend.database.get_db")
    def test_delete_model(self, mock_get_db):
        """Test deleting a model."""
        # Mock database session
        mock_db = MagicMock()
        mock_model = MagicMock()
        mock_db.query().filter().first.return_value = mock_model
        mock_get_db.return_value.__enter__.return_value = mock_db
        
        # Delete model
        result = delete_model(1)
        
        # Check that the model was deleted
        mock_db.delete.assert_called_once_with(mock_model)
        mock_db.commit.assert_called_once()
        
        # Check that deletion was successful
        self.assertTrue(result)


class TestInference(unittest.TestCase):
    """Test inference functionality."""
    
    def test_generate_response(self):
        """Test generating a response."""
        # Create a mock model
        mock_model = MagicMock()
        mock_model.generate_with_context.return_value = "This is a test response."
        
        # Create mock documents
        documents = [
            {"id": 1, "content": "Document 1 content", "title": "Document 1"},
            {"id": 2, "content": "Document 2 content", "title": "Document 2"}
        ]
        
        # Generate response
        response = generate_response(mock_model, "test query", documents)
        
        # Check that the model was called
        mock_model.generate_with_context.assert_called_once()
        
        # Check that we got the expected response
        self.assertEqual(response, "This is a test response.")


class TestFineTuning(unittest.TestCase):
    """Test fine-tuning functionality."""
    
    @patch("app.backend.database.get_db")
    @patch("app.models.finetune.prepare_model_for_training")
    @patch("app.models.finetune.FineTuningDataset")
    @patch("app.models.finetune.train_model")
    def test_start_training(self, mock_train, mock_dataset, mock_prepare, mock_get_db):
        """Test starting a training run."""
        # Mock database
        mock_db = MagicMock()
        mock_training_run = MagicMock()
        mock_training_run.id = 1
        mock_training_run.learning_rate = 2e-5
        mock_training_run.batch_size = 8
        mock_training_run.num_epochs = 3
        mock_training_run.use_peft = True
        mock_training_run.peft_method = "lora"
        mock_training_run.use_quantization = False
        mock_training_run.training_data_path = "training_data.jsonl"
        mock_db.query().filter().first.side_effect = [
            mock_training_run,  # First call for training run
            MagicMock(),        # Second call for base model
            MagicMock()         # Third call for finetuned model
        ]
        mock_get_db.return_value.__enter__.return_value = mock_db
        
        # Mock model preparation
        mock_model = MagicMock()
        mock_tokenizer = MagicMock()
        mock_prepare.return_value = (mock_model, mock_tokenizer)
        
        # Mock dataset
        mock_dataset_instance = MagicMock()
        mock_dataset.return_value = mock_dataset_instance
        
        # Mock training
        mock_train.return_value = {
            "loss": [0.5, 0.4, 0.3],
            "eval": {"accuracy": 0.85}
        }
        
        # Start training
        with patch("torch.utils.data.random_split") as mock_split:
            mock_split.return_value = (mock_dataset_instance, mock_dataset_instance)
            start_training(1, 2, 3)
        
        # Check that training was started
        mock_prepare.assert_called_once()
        mock_dataset.assert_called_once()
        mock_train.assert_called_once()
        
        # Check that training run was updated
        self.assertEqual(mock_training_run.status, "completed")
        mock_db.commit.assert_called()


if __name__ == "__main__":
    unittest.main()