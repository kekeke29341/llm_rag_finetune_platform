"""
Tests for the frontend functionality.
"""

import unittest
from unittest.mock import MagicMock, patch

import pandas as pd
import streamlit as st

from app.frontend.components.model_card import render_model_card
from app.frontend.components.visualization import format_document_preview, plot_bar_comparison


class TestComponents(unittest.TestCase):
    """Test frontend components."""
    
    def test_format_document_preview(self):
        """Test document preview formatting."""
        # Test with short text
        short_text = "This is a short text."
        preview = format_document_preview(short_text, max_length=100)
        self.assertEqual(preview, short_text)
        
        # Test with long text
        long_text = "This is a long text." * 20  # Repeat to make it longer
        preview = format_document_preview(long_text, max_length=50)
        self.assertEqual(len(preview), 53)  # 50 chars + 3 for "..."
        self.assertTrue(preview.endswith("..."))
        
        # Test with empty text
        empty_text = ""
        preview = format_document_preview(empty_text)
        self.assertEqual(preview, "_No content available_")
        
        # Test with None
        none_text = None
        preview = format_document_preview(none_text)
        self.assertEqual(preview, "_No content available_")
    
    @patch("plotly.express.bar")
    def test_plot_bar_comparison(self, mock_px_bar):
        """Test bar comparison plot."""
        # Mock the plotly express bar function
        mock_fig = MagicMock()
        mock_px_bar.return_value = mock_fig
        
        # Create bar comparison
        data = {"Model A": 0.85, "Model B": 0.90}
        fig = plot_bar_comparison(data, title="Accuracy Comparison")
        
        # Check that plotly express was called with the right arguments
        mock_px_bar.assert_called_once()
        call_args = mock_px_bar.call_args[1]
        self.assertEqual(call_args["title"], "Accuracy Comparison")
        self.assertEqual(call_args["x"], ["Model A", "Model B"])
        self.assertEqual(call_args["y"], [0.85, 0.90])
        
        # Check that we got the right figure
        self.assertEqual(fig, mock_fig)
    
    @patch("streamlit.markdown")
    @patch("streamlit.dataframe")
    @patch("streamlit.plotly_chart")
    def test_render_model_card(self, mock_plotly_chart, mock_dataframe, mock_markdown):
        """Test model card rendering."""
        # Mock model data
        model = {
            "id": 1,
            "name": "test-model",
            "provider": "huggingface",
            "base_model": "bert-base-uncased",
            "is_finetuned": True,
            "description": "Test model description",
            "parameters": {"param1": "value1", "param2": "value2"},
            "created_at": "2023-01-01T00:00:00",
            "updated_at": "2023-01-01T00:00:00"
        }
        
        # Mock metrics
        metrics = {
            "accuracy": 0.85,
            "precision": 0.82,
            "recall": 0.88,
            "f1": 0.85
        }
        
        # Render model card
        render_model_card(model, metrics)
        
        # Check that markdown was called multiple times with model info
        mock_markdown.assert_called()
        
        # Check that dataframe was called for parameters
        mock_dataframe.assert_called()
        
        # Check that plotly chart was called for metrics visualization
        mock_plotly_chart.assert_called()


class TestPages(unittest.TestCase):
    """Test frontend pages."""
    
    @patch("app.frontend.pages.home.fetch_platform_stats")
    @patch("streamlit.title")
    @patch("streamlit.markdown")
    @patch("streamlit.columns")
    def test_home_page(self, mock_columns, mock_markdown, mock_title, mock_fetch_stats):
        """Test home page rendering."""
        from app.frontend.pages.home import show_home_page
        
        # Mock fetch_platform_stats
        mock_fetch_stats.return_value = {
            "document_count": 10,
            "model_count": 5,
            "finetuned_model_count": 2,
            "training_run_count": 3
        }
        
        # Mock columns
        mock_col1 = MagicMock()
        mock_col2 = MagicMock()
        mock_col3 = MagicMock()
        mock_col4 = MagicMock()
        mock_columns.return_value = [mock_col1, mock_col2, mock_col3, mock_col4]
        
        # Show home page
        show_home_page()
        
        # Check that title was called
        mock_title.assert_called_once()
        
        # Check that markdown was called
        mock_markdown.assert_called()
        
        # Check that columns were created
        mock_columns.assert_called_once()
    
    @patch("app.frontend.pages.search.fetch_models")
    @patch("app.frontend.pages.search.fetch_documents")
    @patch("streamlit.title")
    @patch("streamlit.tabs")
    def test_search_page(self, mock_tabs, mock_title, mock_fetch_docs, mock_fetch_models):
        """Test search page rendering."""
        from app.frontend.pages.search import show_search_page
        
        # Mock fetch_models
        mock_fetch_models.return_value = [
            {"id": 1, "name": "Model 1", "provider": "openai"},
            {"id": 2, "name": "Model 2", "provider": "huggingface"}
        ]
        
        # Mock fetch_documents
        mock_fetch_docs.return_value = [
            {"id": 1, "title": "Document 1", "doc_type": "pdf", "is_indexed": True, "created_at": "2023-01-01T00:00:00"},
            {"id": 2, "title": "Document 2", "doc_type": "txt", "is_indexed": False, "created_at": "2023-01-02T00:00:00"}
        ]
        
        # Mock tabs
        mock_tab1 = MagicMock()
        mock_tab2 = MagicMock()
        mock_tabs.return_value = [mock_tab1, mock_tab2]
        
        # Show search page
        show_search_page()
        
        # Check that title was called
        mock_title.assert_called_once()
        
        # Check that tabs were created
        mock_tabs.assert_called_once()
    
    @patch("app.frontend.pages.finetune.fetch_models")
    @patch("app.frontend.pages.finetune.fetch_training_runs")
    @patch("streamlit.title")
    @patch("streamlit.tabs")
    def test_finetune_page(self, mock_tabs, mock_title, mock_fetch_runs, mock_fetch_models):
        """Test fine-tuning page rendering."""
        from app.frontend.pages.finetune import show_finetune_page
        
        # Mock fetch_models
        mock_fetch_models.return_value = [
            {"id": 1, "name": "Model 1", "provider": "openai", "is_finetuned": False},
            {"id": 2, "name": "Model 2", "provider": "huggingface", "is_finetuned": False}
        ]
        
        # Mock fetch_training_runs
        mock_fetch_runs.return_value = [
            {"id": 1, "model_id": 3, "status": "completed", "learning_rate": 2e-5, "batch_size": 8, "num_epochs": 3},
            {"id": 2, "model_id": 4, "status": "running", "learning_rate": 1e-5, "batch_size": 4, "num_epochs": 5}
        ]
        
        # Mock tabs
        mock_tab1 = MagicMock()
        mock_tab2 = MagicMock()
        mock_tab3 = MagicMock()
        mock_tabs.return_value = [mock_tab1, mock_tab2, mock_tab3]
        
        # Show fine-tuning page
        show_finetune_page()
        
        # Check that title was called
        mock_title.assert_called_once()
        
        # Check that tabs were created
        mock_tabs.assert_called_once()
    
    @patch("app.frontend.pages.results.fetch_models")
    @patch("app.frontend.pages.results.fetch_training_runs")
    @patch("streamlit.title")
    @patch("streamlit.tabs")
    def test_results_page(self, mock_tabs, mock_title, mock_fetch_runs, mock_fetch_models):
        """Test results page rendering."""
        from app.frontend.pages.results import show_results_page
        
        # Mock fetch_models
        mock_fetch_models.return_value = [
            {"id": 1, "name": "Model 1", "provider": "openai", "is_finetuned": True, "base_model": "gpt-3.5-turbo"},
            {"id": 2, "name": "Model 2", "provider": "huggingface", "is_finetuned": True, "base_model": "bert-base-uncased"}
        ]
        
        # Mock fetch_training_runs
        mock_fetch_runs.return_value = [
            {"id": 1, "model_id": 1, "status": "completed", "metrics": '{"loss":[0.5,0.4,0.3],"eval":{"accuracy":0.85}}'},
            {"id": 2, "model_id": 2, "status": "completed", "metrics": '{"loss":[0.6,0.5,0.4],"eval":{"accuracy":0.80}}'}
        ]
        
        # Mock tabs
        mock_tab1 = MagicMock()
        mock_tab2 = MagicMock()
        mock_tabs.return_value = [mock_tab1, mock_tab2]
        
        # Show results page
        show_results_page()
        
        # Check that title was called
        mock_title.assert_called_once()
        
        # Check that tabs were created
        mock_tabs.assert_called_once()
    
    @patch("app.frontend.pages.compare.fetch_models")
    @patch("streamlit.title")
    @patch("streamlit.columns")
    def test_compare_page(self, mock_columns, mock_title, mock_fetch_models):
        """Test compare page rendering."""
        from app.frontend.pages.compare import show_compare_page
        
        # Mock fetch_models
        mock_fetch_models.return_value = [
            {"id": 1, "name": "Model 1", "provider": "openai"},
            {"id": 2, "name": "Model 2", "provider": "huggingface"}
        ]
        
        # Mock columns
        mock_col1 = MagicMock()
        mock_col2 = MagicMock()
        mock_columns.return_value = [mock_col1, mock_col2]
        
        # Show compare page
        show_compare_page()
        
        # Check that title was called
        mock_title.assert_called_once()


if __name__ == "__main__":
    unittest.main()