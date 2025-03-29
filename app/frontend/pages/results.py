"""
Results page for the Streamlit frontend.
"""

import json
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from app.config import config


def fetch_models() -> List[Dict]:
    """Fetch available models from the API."""
    try:
        response = requests.get("http://localhost:8000/models")
        return response.json() if response.status_code == 200 else []
    except Exception as e:
        st.error(f"Error fetching models: {e}")
        return []


def fetch_training_runs(model_id: Optional[int] = None) -> List[Dict]:
    """Fetch training runs from the API."""
    try:
        url = "http://localhost:8000/training/runs"
        if model_id:
            url += f"?model_id={model_id}"
        
        response = requests.get(url)
        return response.json() if response.status_code == 200 else []
    except Exception as e:
        st.error(f"Error fetching training runs: {e}")
        return []


def create_radar_chart(metrics: Dict[str, float], title: str) -> go.Figure:
    """Create a radar chart for model metrics."""
    categories = list(metrics.keys())
    values = list(metrics.values())
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        name=title
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )
        ),
        showlegend=True,
        title=title
    )
    
    return fig


def format_duration(seconds: float) -> str:
    """Format duration in seconds to a readable string."""
    if seconds < 60:
        return f"{seconds:.2f} seconds"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.2f} minutes"
    else:
        hours = seconds / 3600
        return f"{hours:.2f} hours"


def show_model_performance():
    """Show model performance metrics."""
    st.subheader("Model Performance")
    
    # Get models
    models = fetch_models()
    
    if not models:
        st.error("No models available.")
        return
    
    # Filter to fine-tuned models
    finetuned_models = [m for m in models if m.get("is_finetuned", False)]
    
    if not finetuned_models:
        st.info("No fine-tuned models found.")
        return
    
    # Model selection
    model_options = {f"{m['name']} ({m['base_model'] or 'N/A'})": m["id"] for m in finetuned_models}
    selected_model = st.selectbox("Select Model", options=list(model_options.keys()))
    model_id = model_options[selected_model]
    
    # Get training runs for this model
    training_runs = fetch_training_runs(model_id)
    
    if not training_runs:
        st.info(f"No training runs found for the selected model.")
        return
    
    # Most recent completed run
    completed_runs = [run for run in training_runs if run.get("status") == "completed"]
    
    if not completed_runs:
        st.info(f"No completed training runs found for the selected model.")
        return
    
    latest_run = max(completed_runs, key=lambda x: pd.to_datetime(x.get("end_time", x.get("created_at"))))
    
    # Display training parameters
    st.markdown("### Training Parameters")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Learning Rate", f"{latest_run['learning_rate']:.6f}")
    
    with col2:
        st.metric("Batch Size", latest_run["batch_size"])
    
    with col3:
        st.metric("Epochs", latest_run["num_epochs"])
    
    with col4:
        if "start_time" in latest_run and "end_time" in latest_run and latest_run["start_time"] and latest_run["end_time"]:
            start_time = pd.to_datetime(latest_run["start_time"])
            end_time = pd.to_datetime(latest_run["end_time"])
            duration = (end_time - start_time).total_seconds()
            st.metric("Training Time", format_duration(duration))
        else:
            st.metric("Training Time", "N/A")
    
    # Display metrics if available
    if latest_run.get("metrics"):
        st.markdown("### Evaluation Metrics")
        
        metrics = json.loads(latest_run["metrics"]) if isinstance(latest_run["metrics"], str) else latest_run["metrics"]
        
        # Training loss
        if "loss" in metrics:
            loss_df = pd.DataFrame({
                "epoch": list(range(1, len(metrics["loss"]) + 1)),
                "loss": metrics["loss"]
            })
            
            fig = px.line(
                loss_df,
                x="epoch",
                y="loss",
                title="Training Loss",
                markers=True
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Evaluation metrics
        if "eval" in metrics:
            eval_metrics = metrics["eval"]
            
            if isinstance(eval_metrics, dict):
                # Display metrics table
                st.markdown("#### Evaluation Results")
                
                eval_df = pd.DataFrame(eval_metrics.items(), columns=["Metric", "Value"])
                
                col_a, col_b = st.columns([1, 2])
                
                with col_a:
                    st.dataframe(eval_df, use_container_width=True)
                
                with col_b:
                    # Create radar chart for classification metrics
                    classification_metrics = {k: v for k, v in eval_metrics.items() if k in ["accuracy", "precision", "recall", "f1"]}
                    
                    if classification_metrics:
                        radar_fig = create_radar_chart(classification_metrics, "Classification Metrics")
                        st.plotly_chart(radar_fig, use_container_width=True)
                
                # Text generation metrics
                text_metrics = {k: v for k, v in eval_metrics.items() if k in ["rouge1", "rouge2", "rougeL", "bleu", "meteor"]}
                
                if text_metrics:
                    st.markdown("#### Text Generation Metrics")
                    
                    text_df = pd.DataFrame(text_metrics.items(), columns=["Metric", "Value"])
                    
                    fig = px.bar(
                        text_df,
                        x="Metric",
                        y="Value",
                        title="Text Generation Metrics",
                        text="Value"
                    )
                    fig.update_traces(texttemplate='%{text:.4f}', textposition='outside')
                    st.plotly_chart(fig, use_container_width=True)


def show_search_performance():
    """Show search performance metrics."""
    st.subheader("Search Performance")
    
    # Placeholder for search query history and performance analysis
    st.info("This section will display search performance metrics once search functionality is integrated.")
    
    # Sample data for illustration
    sample_data = {
        "query_length": [5, 10, 15, 20, 25, 30, 35, 40, 45, 50],
        "retrieval_time": [0.12, 0.18, 0.22, 0.25, 0.28, 0.32, 0.35, 0.38, 0.42, 0.45],
        "generation_time": [0.5, 0.8, 1.1, 1.4, 1.7, 2.0, 2.3, 2.6, 2.9, 3.2],
        "total_time": [0.62, 0.98, 1.32, 1.65, 1.98, 2.32, 2.65, 2.98, 3.32, 3.65],
    }
    
    sample_df = pd.DataFrame(sample_data)
    
    # Performance by query length
    st.markdown("### Response Time vs. Query Length")
    
    fig = px.scatter(
        sample_df,
        x="query_length",
        y=["retrieval_time", "generation_time", "total_time"],
        title="Response Time vs. Query Length",
        labels={"value": "Time (seconds)", "query_length": "Query Length (words)", "variable": "Metric"},
        opacity=0.7,
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Distribution of response times
    st.markdown("### Response Time Distribution")
    
    hist_fig = px.histogram(
        sample_df["total_time"],
        nbins=20,
        title="Distribution of Response Times",
        labels={"value": "Time (seconds)", "count": "Frequency"},
    )
    
    st.plotly_chart(hist_fig, use_container_width=True)


def show_results_page():
    """Show the results page."""
    st.title("📊 Model Results & Analytics")
    
    # Tabs for model performance and search performance
    tab1, tab2 = st.tabs(["Model Performance", "Search Performance"])
    
    with tab1:
        show_model_performance()
    
    with tab2:
        show_search_performance()
