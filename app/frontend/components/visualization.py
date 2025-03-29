"""
Visualization components for the Streamlit frontend.
"""

import json
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def format_document_preview(text: str, max_length: int = 300) -> str:
    """
    Format a document preview with limited length.
    
    Args:
        text: The document text.
        max_length: Maximum length for preview.
        
    Returns:
        Formatted preview text.
    """
    if not text:
        return "_No content available_"
    
    # Truncate if too long
    if len(text) > max_length:
        return text[:max_length] + "..."
    
    return text


def plot_metrics_over_time(
    metrics_data: Dict[str, List[float]],
    title: str = "Metrics Over Time"
) -> go.Figure:
    """
    Create a line plot of metrics over time.
    
    Args:
        metrics_data: Dictionary of metric names and values.
        title: Plot title.
        
    Returns:
        Plotly figure.
    """
    # Prepare data
    data_frames = []
    
    for metric_name, values in metrics_data.items():
        df = pd.DataFrame({
            "step": list(range(1, len(values) + 1)),
            "value": values,
            "metric": [metric_name] * len(values)
        })
        data_frames.append(df)
    
    combined_df = pd.concat(data_frames, ignore_index=True)
    
    # Create plot
    fig = px.line(
        combined_df,
        x="step",
        y="value",
        color="metric",
        title=title,
        markers=True,
        labels={"step": "Step", "value": "Value", "metric": "Metric"}
    )
    
    return fig


def plot_radar_chart(
    metrics: Dict[str, float],
    title: str = "Model Metrics"
) -> go.Figure:
    """
    Create a radar chart for model metrics.
    
    Args:
        metrics: Dictionary of metric names and values.
        title: Plot title.
        
    Returns:
        Plotly figure.
    """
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


def plot_confusion_matrix(
    confusion_matrix: List[List[int]],
    class_names: Optional[List[str]] = None,
    title: str = "Confusion Matrix"
) -> go.Figure:
    """
    Create a heatmap visualization of a confusion matrix.
    
    Args:
        confusion_matrix: 2D matrix of confusion values.
        class_names: Optional list of class names.
        title: Plot title.
        
    Returns:
        Plotly figure.
    """
    if class_names is None:
        class_names = [str(i) for i in range(len(confusion_matrix))]
    
    fig = px.imshow(
        confusion_matrix,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=class_names,
        y=class_names,
        title=title,
        color_continuous_scale="Blues"
    )
    
    # Add count annotations
    annotations = []
    for i, row in enumerate(confusion_matrix):
        for j, value in enumerate(row):
            annotations.append(
                dict(
                    x=j,
                    y=i,
                    text=str(value),
                    showarrow=False,
                    font=dict(color="white" if value > np.max(confusion_matrix) / 2 else "black")
                )
            )
    
    fig.update_layout(annotations=annotations)
    
    return fig


def plot_bar_comparison(
    data: Dict[str, Union[float, int]],
    title: str = "Comparison",
    color_discrete_sequence: Optional[List[str]] = None
) -> go.Figure:
    """
    Create a bar chart for comparing values.
    
    Args:
        data: Dictionary of labels and values.
        title: Plot title.
        color_discrete_sequence: Optional color sequence.
        
    Returns:
        Plotly figure.
    """
    labels = list(data.keys())
    values = list(data.values())
    
    fig = px.bar(
        x=labels,
        y=values,
        title=title,
        labels={"x": "", "y": "Value"},
        text=values,
        color_discrete_sequence=color_discrete_sequence
    )
    
    fig.update_traces(texttemplate='%{text:.4f}', textposition='outside')
    
    return fig


def render_model_comparison(
    model_a: Dict,
    model_b: Dict,
    metrics_a: Optional[Dict] = None,
    metrics_b: Optional[Dict] = None
) -> None:
    """
    Render a visual comparison of two models.
    
    Args:
        model_a: First model data.
        model_b: Second model data.
        metrics_a: Optional metrics for first model.
        metrics_b: Optional metrics for second model.
    """
    # Model details
    st.markdown("### Model Comparison")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"#### {model_a['name']}")
        st.markdown(f"**Provider:** {model_a['provider']}")
        st.markdown(f"**Base Model:** {model_a.get('base_model', 'N/A')}")
        st.markdown(f"**Fine-tuned:** {'Yes' if model_a.get('is_finetuned', False) else 'No'}")
    
    with col2:
        st.markdown(f"#### {model_b['name']}")
        st.markdown(f"**Provider:** {model_b['provider']}")
        st.markdown(f"**Base Model:** {model_b.get('base_model', 'N/A')}")
        st.markdown(f"**Fine-tuned:** {'Yes' if model_b.get('is_finetuned', False) else 'No'}")
    
    # Metrics comparison if available
    if metrics_a and metrics_b:
        st.markdown("### Metrics Comparison")
        
        # Find common metrics
        common_metrics = set(metrics_a.keys()).intersection(set(metrics_b.keys()))
        
        if common_metrics:
            # Create comparison data
            comparison_data = {
                metric: [metrics_a[metric], metrics_b[metric]]
                for metric in common_metrics
            }
            
            comparison_df = pd.DataFrame(
                comparison_data,
                index=[model_a['name'], model_b['name']]
            )
            
            # Display as table
            st.dataframe(comparison_df, use_container_width=True)
            
            # Visualize each metric
            for metric in common_metrics:
                fig = px.bar(
                    x=[model_a['name'], model_b['name']],
                    y=[metrics_a[metric], metrics_b[metric]],
                    title=f"{metric.title()} Comparison",
                    text=[metrics_a[metric], metrics_b[metric]]
                )
                fig.update_traces(texttemplate='%{text:.4f}', textposition='outside')
                st.plotly_chart(fig, use_container_width=True)
