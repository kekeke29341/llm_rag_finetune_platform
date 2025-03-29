"""
Search page for the Streamlit frontend.
"""

import json
import time
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd
import requests
import streamlit as st
from streamlit_chat import message

from app.config import config
from app.frontend.components.visualization import format_document_preview


def fetch_models() -> List[Dict]:
    """Fetch available models from the API."""
    try:
        response = requests.get("http://localhost:8000/models")
        return response.json() if response.status_code == 200 else []
    except Exception as e:
        st.error(f"Error fetching models: {e}")
        return []


def fetch_documents() -> List[Dict]:
    """Fetch available documents from the API."""
    try:
        response = requests.get("http://localhost:8000/documents")
        return response.json() if response.status_code == 200 else []
    except Exception as e:
        st.error(f"Error fetching documents: {e}")
        return []


def process_document(document_id: int) -> None:
    """Process a document."""
    try:
        response = requests.post(f"http://localhost:8000/documents/{document_id}/process")
        if response.status_code == 200:
            st.success(f"Document processed successfully")
        else:
            st.error(f"Error processing document: {response.text}")
    except Exception as e:
        st.error(f"Error processing document: {e}")


def index_document(document_id: int) -> None:
    """Index a document."""
    try:
        response = requests.post(f"http://localhost:8000/documents/{document_id}/index")
        if response.status_code == 200:
            st.success(f"Document indexed successfully")
        else:
            st.error(f"Error indexing document: {response.text}")
    except Exception as e:
        st.error(f"Error indexing document: {e}")


def upload_document(file, process: bool = True, index: bool = False) -> Optional[Dict]:
    """Upload a document."""
    try:
        files = {"file": file}
        data = {"process": json.dumps(process), "index": json.dumps(index)}
        
        response = requests.post(
            "http://localhost:8000/documents/upload",
            files=files,
            data=data
        )
        
        if response.status_code == 200:
            st.success(f"Document uploaded successfully")
            return response.json()
        else:
            st.error(f"Error uploading document: {response.text}")
            return None
    except Exception as e:
        st.error(f"Error uploading document: {e}")
        return None


def perform_search(query: str, model_id: int, top_k: int = 5) -> Optional[Dict]:
    """Perform a search query."""
    try:
        data = {
            "query": query,
            "model_id": model_id,
            "top_k": top_k
        }
        
        with st.spinner("Searching..."):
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


def show_document_management():
    """Show the document management section."""
    st.subheader("Document Management")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Document upload
        st.markdown("### Upload Document")
        uploaded_file = st.file_uploader("Choose a file", type=["txt", "pdf", "docx", "md", "csv", "json"])
        
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            process = st.checkbox("Process after upload", value=True)
        with col_b:
            index = st.checkbox("Index after processing", value=True)
        with col_c:
            if uploaded_file and st.button("Upload", key="upload_btn", use_container_width=True):
                upload_document(uploaded_file, process, index)
    
    with col2:
        st.markdown("### Supported File Types")
        st.json(config.rag.supported_document_types)
    
    # Document list
    st.markdown("### Document List")
    documents = fetch_documents()
    
    if not documents:
        st.info("No documents found. Upload some documents to get started.")
    else:
        df = pd.DataFrame(documents)
        df = df[["id", "title", "doc_type", "is_indexed", "created_at"]]
        df["created_at"] = pd.to_datetime(df["created_at"]).dt.strftime("%Y-%m-%d %H:%M")
        
        # Add action buttons
        action_col, df_col = st.columns([1, 3])
        
        with action_col:
            selected_doc_id = st.selectbox("Select Document", df["id"].tolist(), format_func=lambda x: df[df["id"] == x]["title"].iloc[0])
            
            st.markdown("### Actions")
            if st.button("Process Document", key="process_btn", use_container_width=True):
                process_document(selected_doc_id)
            
            if st.button("Index Document", key="index_btn", use_container_width=True):
                index_document(selected_doc_id)
        
        with df_col:
            st.dataframe(df, use_container_width=True)


def show_search_interface():
    """Show the search interface."""
    st.subheader("RAG Search")
    
    # Initialize chat history if not exists
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    # Model selection
    models = fetch_models()
    
    if not models:
        st.error("No models available. Please add models first.")
        return
    
    model_options = {f"{m['name']} ({m['provider']})": m["id"] for m in models}
    selected_model = st.selectbox("Select Model", options=list(model_options.keys()))
    model_id = model_options[selected_model]
    
    # Search parameters
    col1, col2 = st.columns([3, 1])
    
    with col1:
        top_k = st.slider("Number of documents to retrieve", min_value=1, max_value=20, value=config.rag.top_k_retrieval)
    
    with col2:
        threshold = st.slider("Similarity threshold", min_value=0.0, max_value=1.0, value=config.rag.similarity_threshold, step=0.05)
    
    # Query input
    query = st.text_area("Enter your query", height=100)
    
    if st.button("Search", key="search_btn", use_container_width=True):
        if not query.strip():
            st.warning("Please enter a query.")
        else:
            # Perform search
            search_result = perform_search(query, model_id, top_k)
            
            if search_result:
                # Add to chat history
                timestamp = datetime.now().strftime("%H:%M:%S")
                st.session_state.chat_history.append({
                    "timestamp": timestamp,
                    "query": query,
                    "response": search_result["response"],
                    "documents": search_result["documents"],
                    "retrieval_time": search_result["retrieval_time"],
                    "generation_time": search_result["generation_time"],
                })
    
    # Display chat history
    st.subheader("Chat History")
    
    if not st.session_state.chat_history:
        st.info("No search history yet. Try searching something!")
    else:
        # Display messages
        for i, chat in enumerate(reversed(st.session_state.chat_history)):
            message(chat["query"], is_user=True, key=f"user_{i}")
            message(chat["response"], key=f"bot_{i}")
            
            with st.expander(f"Retrieved Documents (Time: {chat['retrieval_time']:.2f}s)"):
                for j, doc in enumerate(chat["documents"]):
                    st.markdown(f"**Document {j+1}**: {doc.get('title', 'Untitled')} (Score: {doc.get('score', 0):.4f})")
                    st.markdown(format_document_preview(doc.get("content", "")))
                    st.markdown("---")


def show_search_page():
    """Show the search page."""
    st.title("🔍 RAG Search")
    
    # Tabs for document management and search
    tab1, tab2 = st.tabs(["Document Management", "Search Interface"])
    
    with tab1:
        show_document_management()
    
    with tab2:
        show_search_interface()
