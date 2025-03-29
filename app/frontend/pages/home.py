"""
Home page for the Streamlit frontend.
"""

import requests
import streamlit as st

from app.config import config


def fetch_platform_stats():
    """Fetch platform statistics from the API."""
    try:
        # Document count
        response = requests.get("http://localhost:8000/documents")
        documents = response.json() if response.status_code == 200 else []
        
        # Model count
        response = requests.get("http://localhost:8000/models")
        models = response.json() if response.status_code == 200 else []
        
        # Training run count
        response = requests.get("http://localhost:8000/training/runs")
        training_runs = response.json() if response.status_code == 200 else []
        
        stats = {
            "document_count": len(documents),
            "model_count": len(models),
            "finetuned_model_count": len([m for m in models if m.get("is_finetuned", False)]),
            "training_run_count": len(training_runs),
        }
        
        return stats
    except Exception as e:
        st.error(f"Error fetching platform stats: {e}")
        return {
            "document_count": 0,
            "model_count": 0,
            "finetuned_model_count": 0,
            "training_run_count": 0,
        }


def show_home_page():
    """Show the home page."""
    st.title("🤖 LLM RAG Fine-tuning Platform")
    
    st.markdown("""
    Welcome to the LLM RAG Fine-tuning Platform! This platform allows you to:
    
    - **Search** documents using Retrieval-Augmented Generation (RAG)
    - **Fine-tune** various language models on your data
    - **Compare** performance of different models
    - **Analyze** results and improve your models
    """)
    
    # Stats
    st.subheader("Platform Statistics")
    
    stats = fetch_platform_stats()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Documents", stats["document_count"])
    with col2:
        st.metric("Models", stats["model_count"])
    with col3:
        st.metric("Fine-tuned Models", stats["finetuned_model_count"])
    with col4:
        st.metric("Training Runs", stats["training_run_count"])
    
    # Recent activity
    st.subheader("Getting Started")
    
    with st.expander("🔍 How to use the Search feature", expanded=True):
        st.markdown("""
        1. Navigate to the **Search** page
        2. Upload and index documents (if you haven't already)
        3. Enter your query and select a model
        4. View the RAG-powered response
        """)
    
    with st.expander("🧠 How to Fine-tune a model"):
        st.markdown("""
        1. Navigate to the **Fine-tuning** page
        2. Select a base model to fine-tune
        3. Upload your training data
        4. Configure training parameters
        5. Start training and monitor progress
        """)
    
    with st.expander("📊 How to compare models"):
        st.markdown("""
        1. Navigate to the **Compare Models** page
        2. Select the models you want to compare
        3. Choose evaluation metrics
        4. Run comparison on test queries
        5. Analyze the results
        """)
    
    # System information
    st.subheader("System Information")
    
    system_info = {
        "App Version": config.app_version,
        "API Endpoint": f"http://localhost:{config.api_port}",
        "Default RAG Retrieval": f"Top {config.rag.top_k_retrieval} documents",
        "Embedding Model": config.rag.embedding_model,
        "Vector Store": config.rag.vector_store_type,
        "Training Device": config.training.device,
    }
    
    st.json(system_info)
