"""
Compare page for the Streamlit frontend.
"""

import json
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from streamlit_chat import message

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


def perform_search(query: str, model_id: int, top_k: int = 5) -> Optional[Dict]:
    """Perform a search query."""
    try:
        data = {
            "query": query,
            "model_id": model_id,
            "top_k": top_k
        }
        
        with st.spinner(f"Searching with model {model_id}..."):
            response = requests.post(
                "http://localhost:8000/search",
                json=data
            )
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error performing search: {response.text}")
            return None
    except Exception as e:
        st.error(f"Error performing search: {e}")
        return None


def create_comparison_chart(metrics_data: Dict[str, Dict[str, float]], metric_name: str) -> go.Figure:
    """Create a comparison chart for a specific metric across models."""
    models = list(metrics_data.keys())
    values = [metrics_data[model].get(metric_name, 0) for model in models]
    
    fig = px.bar(
        x=models,
        y=values,
        text=values,
        title=f"Comparison of {metric_name.title()} Across Models",
        labels={"x": "Model", "y": metric_name.title()},
    )
    
    fig.update_traces(texttemplate='%{text:.4f}', textposition='outside')
    
    return fig


def show_comparison_interface():
    """Show the model comparison interface."""
    st.subheader("Model Comparison")
    
    # Get models
    models = fetch_models()
    
    if not models:
        st.error("No models available.")
        return
    
    # Model selection
    st.markdown("### Select Models to Compare")
    
    model_options = {f"{m['name']} ({m['provider']})": m["id"] for m in models}
    
    col1, col2 = st.columns(2)
    
    with col1:
        model_a_name = st.selectbox("Model A", options=list(model_options.keys()), key="model_a")
        model_a_id = model_options[model_a_name]
    
    with col2:
        # Filter out the already selected model
        remaining_options = [m for m in list(model_options.keys()) if m != model_a_name]
        if remaining_options:
            model_b_name = st.selectbox("Model B", options=remaining_options, key="model_b")
            model_b_id = model_options[model_b_name]
        else:
            st.warning("No other models available to compare.")
            return
    
    # Get model details
    model_a = next((m for m in models if m["id"] == model_a_id), None)
    model_b = next((m for m in models if m["id"] == model_b_id), None)
    
    if not model_a or not model_b:
        st.error("Selected models not found.")
        return
    
    # Display model comparison table
    st.markdown("### Model Details")
    
    comparison_data = {
        "Attribute": ["Name", "Provider", "Base Model", "Fine-tuned", "Created"],
        model_a_name: [
            model_a["name"],
            model_a["provider"],
            model_a.get("base_model", "N/A"),
            "Yes" if model_a.get("is_finetuned", False) else "No",
            pd.to_datetime(model_a["created_at"]).strftime("%Y-%m-%d")
        ],
        model_b_name: [
            model_b["name"],
            model_b["provider"],
            model_b.get("base_model", "N/A"),
            "Yes" if model_b.get("is_finetuned", False) else "No",
            pd.to_datetime(model_b["created_at"]).strftime("%Y-%m-%d")
        ]
    }
    
    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, use_container_width=True)
    
    # Comparison options
    st.markdown("### Comparison Method")
    
    comparison_method = st.radio(
        "Select Comparison Method",
        options=["Side by Side Query", "Performance Metrics"],
        horizontal=True
    )
    
    if comparison_method == "Side by Side Query":
        st.markdown("### Side by Side Comparison")
        
        query = st.text_area("Enter Query", height=100, placeholder="Enter your query here...")
        top_k = st.slider("Number of documents to retrieve", min_value=1, max_value=20, value=5)
        
        if st.button("Compare Responses", key="compare_btn", use_container_width=True):
            if not query.strip():
                st.warning("Please enter a query.")
            else:
                # Perform search with both models
                result_a = perform_search(query, model_a_id, top_k)
                result_b = perform_search(query, model_b_id, top_k)
                
                if result_a and result_b:
                    # Display side by side comparison
                    col_a, col_b = st.columns(2)
                    
                    with col_a:
                        st.markdown(f"#### {model_a_name}")
                        message(query, is_user=True, key="user_a")
                        message(result_a["response"], key="bot_a")
                        
                        with st.expander(f"Retrieval Time: {result_a['retrieval_time']:.2f}s, Generation Time: {result_a['generation_time']:.2f}s"):
                            for i, doc in enumerate(result_a["documents"]):
                                st.markdown(f"**Document {i+1}**: Score: {doc.get('score', 0):.4f}")
                                st.markdown(doc.get("content", "")[:200] + "...")
                    
                    with col_b:
                        st.markdown(f"#### {model_b_name}")
                        message(query, is_user=True, key="user_b")
                        message(result_b["response"], key="bot_b")
                        
                        with st.expander(f"Retrieval Time: {result_b['retrieval_time']:.2f}s, Generation Time: {result_b['generation_time']:.2f}s"):
                            for i, doc in enumerate(result_b["documents"]):
                                st.markdown(f"**Document {i+1}**: Score: {doc.get('score', 0):.4f}")
                                st.markdown(doc.get("content", "")[:200] + "...")
                    
                    # Performance comparison
                    st.markdown("### Performance Comparison")
                    
                    perf_data = {
                        "Metric": ["Retrieval Time (s)", "Generation Time (s)", "Total Time (s)"],
                        model_a_name: [
                            result_a["retrieval_time"],
                            result_a["generation_time"],
                            result_a["retrieval_time"] + result_a["generation_time"]
                        ],
                        model_b_name: [
                            result_b["retrieval_time"],
                            result_b["generation_time"],
                            result_b["retrieval_time"] + result_b["generation_time"]
                        ]
                    }
                    
                    perf_df = pd.DataFrame(perf_data)
                    
                    # Display as table
                    st.dataframe(perf_df, use_container_width=True)
                    
                    # Display as chart
                    fig = px.bar(
                        perf_df,
                        x="Metric",
                        y=[model_a_name, model_b_name],
                        barmode="group",
                        title="Performance Comparison",
                        labels={"value": "Time (seconds)", "variable": "Model"}
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
    
    else:  # Performance Metrics
        st.markdown("### Performance Metrics Comparison")
        
        # Get training runs for both models
        runs_a = fetch_training_runs(model_a_id)
        runs_b = fetch_training_runs(model_b_id)
        
        # Check if metrics are available
        has_metrics_a = any(run.get("metrics") for run in runs_a)
        has_metrics_b = any(run.get("metrics") for run in runs_b)
        
        if not has_metrics_a and not has_metrics_b:
            st.info("No performance metrics available for the selected models.")
            
            # Show sample metrics for demonstration
            st.markdown("### Sample Comparison (Demo)")
            
            # Generate sample metrics
            metrics_a = {
                "accuracy": 0.85,
                "precision": 0.82,
                "recall": 0.88,
                "f1": 0.85,
                "rouge1": 0.75,
                "rouge2": 0.65,
                "rougeL": 0.70,
            }
            
            metrics_b = {
                "accuracy": 0.88,
                "precision": 0.86,
                "recall": 0.89,
                "f1": 0.87,
                "rouge1": 0.78,
                "rouge2": 0.68,
                "rougeL": 0.73,
            }
            
            metrics_data = {
                model_a_name: metrics_a,
                model_b_name: metrics_b
            }
            
            # Classification metrics
            st.markdown("#### Classification Metrics")
            
            classification_metrics = ["accuracy", "precision", "recall", "f1"]
            
            for metric in classification_metrics:
                fig = create_comparison_chart(metrics_data, metric)
                st.plotly_chart(fig, use_container_width=True)
            
            # Text generation metrics
            st.markdown("#### Text Generation Metrics")
            
            generation_metrics = ["rouge1", "rouge2", "rougeL"]
            
            for metric in generation_metrics:
                fig = create_comparison_chart(metrics_data, metric)
                st.plotly_chart(fig, use_container_width=True)
            
            st.warning("Note: This is sample data for demonstration purposes.")
        
        else:
            # Get the latest run with metrics for each model
            latest_run_a = next((run for run in sorted(runs_a, key=lambda x: pd.to_datetime(x.get("end_time", x.get("created_at", ""))), reverse=True) if run.get("metrics")), None)
            latest_run_b = next((run for run in sorted(runs_b, key=lambda x: pd.to_datetime(x.get("end_time", x.get("created_at", ""))), reverse=True) if run.get("metrics")), None)
            
            if latest_run_a and latest_run_b:
                # Extract metrics
                metrics_a = json.loads(latest_run_a["metrics"]) if isinstance(latest_run_a["metrics"], str) else latest_run_a["metrics"]
                metrics_b = json.loads(latest_run_b["metrics"]) if isinstance(latest_run_b["metrics"], str) else latest_run_b["metrics"]
                
                # Extract evaluation metrics
                eval_metrics_a = metrics_a.get("eval", {})
                eval_metrics_b = metrics_b.get("eval", {})
                
                if eval_metrics_a and eval_metrics_b:
                    metrics_data = {
                        model_a_name: eval_metrics_a,
                        model_b_name: eval_metrics_b
                    }
                    
                    # Get common metrics
                    common_metrics = set(eval_metrics_a.keys()).intersection(set(eval_metrics_b.keys()))
                    
                    if common_metrics:
                        for metric in common_metrics:
                            fig = create_comparison_chart(metrics_data, metric)
                            st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.warning("No common metrics found between the models.")
                else:
                    st.warning("Evaluation metrics not available for one or both models.")
            else:
                st.warning("Metrics not available for one or both models.")


def show_compare_page():
    """Show the compare page."""
    st.title("🔄 Model Comparison")
    
    show_comparison_interface()
