"""
Fine-tuning page for the Streamlit frontend.
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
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


def register_model(
    name: str,
    provider: str,
    base_model: Optional[str] = None,
    is_finetuned: bool = False,
    model_path: Optional[str] = None,
    description: Optional[str] = None
) -> Optional[Dict]:
    """Register a new model."""
    try:
        data = {
            "name": name,
            "provider": provider,
            "base_model": base_model,
            "is_finetuned": is_finetuned,
            "model_path": model_path,
            "description": description
        }
        
        response = requests.post(
            "http://localhost:8000/models/register",
            data=data
        )
        
        if response.status_code == 200:
            st.success(f"Model registered successfully")
            return response.json()
        else:
            st.error(f"Error registering model: {response.text}")
            return None
    except Exception as e:
        st.error(f"Error registering model: {e}")
        return None


def start_training(request_data: Dict) -> Optional[Dict]:
    """Start a training run."""
    try:
        response = requests.post(
            "http://localhost:8000/training/start",
            json=request_data
        )
        
        if response.status_code == 200:
            st.success(f"Training started successfully")
            return response.json()
        else:
            st.error(f"Error starting training: {response.text}")
            return None
    except Exception as e:
        st.error(f"Error starting training: {e}")
        return None


def upload_training_data(file) -> str:
    """Upload training data file."""
    try:
        # Create directory if not exists
        os.makedirs(config.rag.raw_data_dir, exist_ok=True)
        
        # Save file to data directory
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        safe_filename = f"training_{timestamp}_{file.name.replace(' ', '_')}"
        file_path = os.path.join(config.rag.raw_data_dir, safe_filename)
        
        with open(file_path, "wb") as buffer:
            buffer.write(file.getbuffer())
        
        st.success(f"Training data uploaded successfully")
        return file_path
    except Exception as e:
        st.error(f"Error uploading training data: {e}")
        raise


def show_model_management():
    """Show the model management section."""
    st.subheader("Model Management")
    
    # Existing models
    st.markdown("### Available Models")
    
    models = fetch_models()
    
    if not models:
        st.info("No models registered yet. Add some models to get started.")
    else:
        # Convert to DataFrame for display
        df = pd.DataFrame(models)
        df = df[["id", "name", "provider", "base_model", "is_finetuned", "created_at"]]
        df["created_at"] = pd.to_datetime(df["created_at"]).dt.strftime("%Y-%m-%d %H:%M")
        df["base_model"] = df["base_model"].fillna("-")
        
        st.dataframe(df, use_container_width=True)
    
    # Register new model
    st.markdown("### Register New Model")
    
    with st.form("register_model_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            model_name = st.text_input("Model Name", placeholder="e.g., gpt-3.5-turbo")
            provider = st.selectbox(
                "Provider",
                options=config.model.available_providers
            )
        
        with col2:
            base_model = st.text_input("Base Model (optional)", placeholder="For fine-tuned models")
            is_finetuned = st.checkbox("Is Fine-tuned", value=False)
        
        model_path = st.text_input("Model Path (optional)", placeholder="For local models")
        description = st.text_area("Description", placeholder="Model description")
        
        submit_button = st.form_submit_button("Register Model")
        
        if submit_button:
            if not model_name:
                st.error("Please enter a model name.")
            else:
                register_model(
                    model_name,
                    provider,
                    base_model if base_model else None,
                    is_finetuned,
                    model_path if model_path else None,
                    description if description else None
                )


def show_training_interface():
    """Show the training interface."""
    st.subheader("Model Fine-tuning")
    
    # Get available models
    models = fetch_models()
    
    if not models:
        st.error("No models available. Please add models first.")
        return
    
    # Filter out already fine-tuned models
    base_models = [m for m in models if not m.get("is_finetuned", False)]
    
    if not base_models:
        st.error("No base models available for fine-tuning. Please add some base models first.")
        return
    
    # Model selection
    model_options = {f"{m['name']} ({m['provider']})": m["id"] for m in base_models}
    selected_model = st.selectbox("Select Base Model", options=list(model_options.keys()))
    base_model_id = model_options[selected_model]
    
    # Set up training form
    with st.form("training_form"):
        st.markdown("### Training Configuration")
        
        # Model name
        output_model_name = st.text_input(
            "Output Model Name",
            value=f"finetuned-{selected_model.split(' ')[0]}-{datetime.now().strftime('%Y%m%d')}"
        )
        
        # Training data
        st.markdown("### Training Data")
        training_data_file = st.file_uploader(
            "Upload Training Data", 
            type=["jsonl", "csv", "txt", "json"]
        )
        
        # Hyperparameters
        st.markdown("### Hyperparameters")
        
        col1, col2 = st.columns(2)
        
        with col1:
            learning_rate = st.number_input(
                "Learning Rate",
                min_value=1e-6,
                max_value=1e-1,
                value=config.training.default_learning_rate,
                format="%.6f",
                step=1e-6
            )
            
            batch_size = st.number_input(
                "Batch Size",
                min_value=1,
                max_value=64,
                value=config.training.default_batch_size
            )
        
        with col2:
            num_epochs = st.number_input(
                "Number of Epochs",
                min_value=1,
                max_value=50,
                value=config.training.default_num_epochs
            )
            
            weight_decay = st.number_input(
                "Weight Decay",
                min_value=0.0,
                max_value=0.1,
                value=config.training.default_weight_decay,
                format="%.4f",
                step=0.001
            )
        
        # Advanced options
        with st.expander("Advanced Options"):
            use_peft = st.checkbox("Use Parameter-Efficient Fine-Tuning (PEFT)", value=config.training.use_peft)
            
            if use_peft:
                peft_method = st.selectbox(
                    "PEFT Method",
                    options=["lora", "prefix", "prompt"],
                    index=0
                )
                
                if peft_method == "lora":
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        lora_r = st.number_input("LoRA r", min_value=1, max_value=64, value=config.training.lora_r)
                    with col_b:
                        lora_alpha = st.number_input("LoRA alpha", min_value=1, max_value=64, value=config.training.lora_alpha)
                    with col_c:
                        lora_dropout = st.number_input("LoRA dropout", min_value=0.0, max_value=0.9, value=config.training.lora_dropout, format="%.2f")
            
            use_quantization = st.checkbox("Use Quantization", value=config.training.use_quantization)
            
            if use_quantization:
                quantization_bits = st.selectbox(
                    "Quantization Bits",
                    options=[4, 8],
                    index=1
                )
        
        # Submit button
        submit_button = st.form_submit_button("Start Fine-tuning")
        
        if submit_button:
            if not training_data_file:
                st.error("Please upload training data.")
            elif not output_model_name:
                st.error("Please enter an output model name.")
            else:
                # Upload training data file
                training_data_path = upload_training_data(training_data_file)
                
                # Prepare training request
                training_request = {
                    "base_model_id": base_model_id,
                    "training_data_path": training_data_path,
                    "output_model_name": output_model_name,
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                    "num_epochs": num_epochs,
                    "use_peft": use_peft,
                    "peft_method": peft_method if use_peft else None,
                    "use_quantization": use_quantization,
                    "quantization_bits": quantization_bits if use_quantization else None
                }
                
                # Start training
                training_run = start_training(training_request)
                
                if training_run:
                    st.success(f"Training started! Training Run ID: {training_run['id']}")


def show_training_runs():
    """Show the training runs section."""
    st.subheader("Training Runs")
    
    # Get training runs
    training_runs = fetch_training_runs()
    
    if not training_runs:
        st.info("No training runs found.")
    else:
        # Convert to DataFrame for display
        df = pd.DataFrame(training_runs)
        df = df[["id", "model_id", "status", "learning_rate", "batch_size", "num_epochs", "start_time", "end_time", "created_at"]]
        
        df["start_time"] = pd.to_datetime(df["start_time"]).dt.strftime("%Y-%m-%d %H:%M") if "start_time" in df else None
        df["end_time"] = pd.to_datetime(df["end_time"]).dt.strftime("%Y-%m-%d %H:%M") if "end_time" in df else None
        df["created_at"] = pd.to_datetime(df["created_at"]).dt.strftime("%Y-%m-%d %H:%M")
        
        # Add training duration
        if "start_time" in df and "end_time" in df:
            df["duration"] = pd.to_datetime(df["end_time"]) - pd.to_datetime(df["start_time"])
            df["duration"] = df["duration"].apply(lambda x: str(x) if pd.notnull(x) else "In progress")
        
        st.dataframe(df, use_container_width=True)
        
        # Select a training run to view details
        if training_runs:
            selected_run_id = st.selectbox(
                "Select Training Run for Details",
                options=[run["id"] for run in training_runs],
                format_func=lambda x: f"Run {x}"
            )
            
            selected_run = next((run for run in training_runs if run["id"] == selected_run_id), None)
            
            if selected_run:
                st.markdown("### Training Run Details")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"**Status:** {selected_run['status']}")
                    st.markdown(f"**Model ID:** {selected_run['model_id']}")
                    st.markdown(f"**Started:** {selected_run.get('start_time', 'Not started')}")
                    st.markdown(f"**Ended:** {selected_run.get('end_time', 'In progress')}")
                
                with col2:
                    st.markdown(f"**Learning Rate:** {selected_run['learning_rate']}")
                    st.markdown(f"**Batch Size:** {selected_run['batch_size']}")
                    st.markdown(f"**Epochs:** {selected_run['num_epochs']}")
                    
                    if "use_peft" in selected_run and selected_run["use_peft"]:
                        st.markdown(f"**PEFT Method:** {selected_run['peft_method']}")
                    
                    if "use_quantization" in selected_run and selected_run["use_quantization"]:
                        st.markdown(f"**Quantization Bits:** {selected_run['quantization_bits']}")
                
                # Metrics visualization if available
                if selected_run.get("metrics"):
                    st.markdown("### Training Metrics")
                    
                    metrics = json.loads(selected_run["metrics"]) if isinstance(selected_run["metrics"], str) else selected_run["metrics"]
                    
                    if "loss" in metrics:
                        # Loss curve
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
                            # Convert to DataFrame for display
                            eval_df = pd.DataFrame(eval_metrics.items(), columns=["Metric", "Value"])
                            
                            col_a, col_b = st.columns(2)
                            
                            with col_a:
                                st.dataframe(eval_df, use_container_width=True)
                            
                            with col_b:
                                fig = px.bar(
                                    eval_df,
                                    x="Metric",
                                    y="Value",
                                    title="Evaluation Metrics",
                                    text="Value"
                                )
                                fig.update_traces(texttemplate='%{text:.4f}', textposition='outside')
                                st.plotly_chart(fig, use_container_width=True)


def show_finetune_page():
    """Show the fine-tuning page."""
    st.title("🧠 Model Fine-tuning")
    
    # Tabs for model management, training interface, and training runs
    tab1, tab2, tab3 = st.tabs(["Model Management", "Training Interface", "Training Runs"])
    
    with tab1:
        show_model_management()
    
    with tab2:
        show_training_interface()
    
    with tab3:
        show_training_runs()