"""
Streamlit frontend application for the LLM RAG Fine-tuning Platform.
"""

import logging
import os
import subprocess
import sys
from typing import Optional

import streamlit as st


from config import config
from app.frontend.pages.compare import show_compare_page
from app.frontend.pages.finetune import show_finetune_page
from app.frontend.pages.home import show_home_page
from app.frontend.pages.results import show_results_page
from app.frontend.pages.search import show_search_page

logger = logging.getLogger(__name__)


def setup_streamlit() -> None:
    """Configure Streamlit page settings."""
    st.set_page_config(
        page_title=config.app_name,
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            "About": f"""
            # {config.app_name} v{config.app_version}
            
            A platform for RAG-based search and LLM fine-tuning.
            """,
        },
    )
    
    # Hide Streamlit menu and footer
    hide_menu_style = """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """
    st.markdown(hide_menu_style, unsafe_allow_html=True)


def initialize_session_state() -> None:
    """Initialize Streamlit session state variables."""
    # Navigation state
    if "current_page" not in st.session_state:
        st.session_state.current_page = "home"
    
    # User preferences
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = False
    
    # Search state
    if "search_history" not in st.session_state:
        st.session_state.search_history = []
    
    # Fine-tuning state
    if "training_runs" not in st.session_state:
        st.session_state.training_runs = []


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


def render_current_page() -> None:
    """Render the currently selected page."""
    pages = {
        "home": show_home_page,
        "search": show_search_page,
        "finetune": show_finetune_page,
        "results": show_results_page,
        "compare": show_compare_page,
    }
    
    current_page = st.session_state.current_page
    page_function = pages.get(current_page, show_home_page)
    page_function()


def start_streamlit_app(port: int = config.frontend_port) -> None:
    """
    Start the Streamlit application on the specified port.
    
    Args:
        port: Port to run the Streamlit app on.
    """
    logger.info(f"Starting Streamlit frontend on port {port}")
    
    # Set the port in environment variable
    os.environ["STREAMLIT_SERVER_PORT"] = str(port)
    
    # Check if running inside Streamlit
    if "STREAMLIT_SCRIPT_PATH" in os.environ:
        # Already running in Streamlit, so initialize the app
        logger.info("Already running inside Streamlit")
        setup_streamlit()
        initialize_session_state()
        create_sidebar()
        render_current_page()
    else:
        # Need to start Streamlit subprocess
        logger.info("Starting new Streamlit process")
        module_path = os.path.abspath(__file__)
        subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", module_path],
            env=os.environ,
        )


if __name__ == "__main__":
    # Executed when run directly through Streamlit
    setup_streamlit()
    initialize_session_state()
    create_sidebar()
    render_current_page()