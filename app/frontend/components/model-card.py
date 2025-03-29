"""
Model card component for the Streamlit frontend.
"""

from typing import Dict, List, Optional

import pandas as pd
import streamlit as st


def render_model_card(
    model: Dict,
    metrics: Optional[Dict] = None,
    show_details: bool = True
) -> None:
    """
    Render a model card with details and metrics.
    
    Args:
        model: Model data dictionary.
        metrics: Optional metrics dictionary.
        show_details: Whether to show detailed information.
    """
    """
    Render a model card with details and metrics.
    
    Args:
        model: Model data dictionary.
        metrics: Optional metrics dictionary.
        show_details: Whether to show detailed information.
    """
    # Card header
    st.markdown(f"### {model['name']}")
    
    # Basic info
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"**Provider:** {model['provider']}")
    
    with col2:
        if model.get('base_model'):
            st.markdown(f"**Base Model:** {model['base_model']}")
        else:
            st.markdown("**Base Model:** N/A")
    
    with col3:
        st.markdown(f"**Fine-tuned:** {'Yes' if model.get('is_finetuned', False) else 'No'}")
    
    # Description
    if model.get('description'):
        st.markdown(f"**Description:** {model['description']}")
    
    # Detailed information if requested
    if show_details:
        with st.expander("Model Details"):
            # Convert created_at to readable format
            created_at = pd.to_datetime(model['created_at']).strftime("%Y-%m-%d %H:%M:%S")
            
            st.markdown(f"**ID:** {model['id']}")
            st.markdown(f"**Created:** {created_at}")
            
            if model.get('model_path'):
                st.markdown(f"**Path:** {model['model_path']}")
            
            # Parameters if available
            if model.get('parameters'):
                st.markdown("**Parameters:**")
                
                parameters = model['parameters']
                if isinstance(parameters, str):
                    try:
                        import json
                        parameters = json.loads(parameters)
                    except:
                        parameters = {"Value": parameters}
                
                # Convert to DataFrame for display
                param_df = pd.DataFrame(
                    [{"Parameter": k, "Value": v} for k, v in parameters.items()]
                )
                st.dataframe(param_df, use_container_width=True)
    
    # Display metrics if available
    if metrics:
        st.markdown("### Model Metrics")
        
        # Convert metrics to DataFrame
        if isinstance(metrics, dict):
            metrics_df = pd.DataFrame(
                [{"Metric": k, "Value": v} for k, v in metrics.items()]
            )
            st.dataframe(metrics_df, use_container_width=True)
        
        # Display visual metrics if appropriate
        if isinstance(metrics, dict) and len(metrics) > 0:
            try:
                import plotly.express as px
                
                fig = px.bar(
                    metrics_df,
                    x="Metric",
                    y="Value",
                    title="Model Performance Metrics",
                    text="Value"
                )
                fig.update_traces(texttemplate='%{text:.4f}', textposition='outside')
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Error displaying metrics visualization: {e}")


def render_model_list(models: List[Dict], cols: int = 2) -> None:
    """
    Render a grid of model cards.
    
    Args:
        models: List of model dictionaries.
        cols: Number of columns in the grid.
    """
    if not models:
        st.info("No models available.")
        return
    
    # Create a grid of model cards
    col_list = st.columns(cols)
    
    for i, model in enumerate(models):
        with col_list[i % cols]:
            with st.container():
                st.markdown(f"### {model['name']}")
                st.markdown(f"**Provider:** {model['provider']}")
                
                if model.get('base_model'):
                    st.markdown(f"**Base:** {model['base_model']}")
                
                st.markdown(f"**Fine-tuned:** {'Yes' if model.get('is_finetuned', False) else 'No'}")
                
                # Actions
                if st.button("Details", key=f"details_{model['id']}"):
                    st.session_state.selected_model_id = model['id']
                    
                st.markdown("---")