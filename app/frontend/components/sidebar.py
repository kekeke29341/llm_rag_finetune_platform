"""
Sidebar component for the Streamlit frontend.
"""

import streamlit as st

from app.config import config


def create_sidebar() -> None:
    """Create the navigation sidebar."""
    with st.sidebar:
        st.title("🤖 LLM RAG Platform")
        st.caption(f"v{config.app_version}")
        
        st.markdown("---")
        
        # Navigation
        st.subheader("Navigation")
        
        if st.button("🏠 Home", key="nav_home", use_container_width=True):
            st.session_state.current_page = "home"
            st.experimental_rerun()
        
        if st.button("🔍 Search", key="nav_search", use_container_width=True):
            st.session_state.current_page = "search"
            st.experimental_rerun()
        
        if st.button("🧠 Fine-tuning", key="nav_finetune", use_container_width=True):
            st.session_state.current_page = "finetune"
            st.experimental_rerun()
        
        if st.button("📊 Results", key="nav_results", use_container_width=True):
            st.session_state.current_page = "results"
            st.experimental_rerun()
        
        if st.button("🔄 Compare Models", key="nav_compare", use_container_width=True):
            st.session_state.current_page = "compare"
            st.experimental_rerun()
        
        st.markdown("---")
        
        # Settings
        st.subheader("Settings")
        
        if st.toggle("🌙 Dark Mode", key="toggle_dark_mode", value=st.session_state.dark_mode):
            st.session_state.dark_mode = True
            # Apply dark theme
            st.markdown("""
            <style>
            :root {
                --background-color: #0e1117;
                --text-color: #fafafa;
            }
            </style>
            """, unsafe_allow_html=True)
        else:
            st.session_state.dark_mode = False
            # Apply light theme
            st.markdown("""
            <style>
            :root {
                --background-color: white;
                --text-color: #31333F;
            }
            </style>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # About
        with st.expander("ℹ️ About"):
            st.markdown("""
            This platform provides RAG-based search and LLM fine-tuning capabilities.
            
            Features:
            - Document indexing and search
            - Multiple LLM support
            - Fine-tuning and evaluation
            - Model comparison
            """)
