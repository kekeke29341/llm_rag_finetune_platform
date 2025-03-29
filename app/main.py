"""
Main entry point for the LLM RAG Fine-tuning Platform.
"""

import argparse
import logging
import os
import sys
from typing import Optional

from app.backend.api import start_api_server
from app.config import config
from app.frontend.app import start_streamlit_app

# Configure logging
logging.basicConfig(
    level=logging.DEBUG if config.debug else logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("app.log"),
    ],
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="LLM RAG Fine-tuning Platform"
    )
    
    parser.add_argument(
        "--mode", 
        type=str, 
        choices=["frontend", "api", "both"],
        default="both",
        help="Run mode: frontend, api, or both"
    )
    
    parser.add_argument(
        "--api-port", 
        type=int, 
        default=config.api_port,
        help="Port for the API server"
    )
    
    parser.add_argument(
        "--frontend-port", 
        type=int, 
        default=config.frontend_port,
        help="Port for the Streamlit frontend"
    )
    
    parser.add_argument(
        "--debug", 
        action="store_true", 
        default=config.debug,
        help="Enable debug mode"
    )
    
    return parser.parse_args()


def main() -> None:
    """Main entry point for the application."""
    args = parse_args()
    
    # Update config with command line arguments
    config.debug = args.debug
    config.api_port = args.api_port
    config.frontend_port = args.frontend_port
    
    logger.info(f"Starting {config.app_name} v{config.app_version}")
    logger.info(f"Debug mode: {config.debug}")
    
    if args.mode in ["api", "both"]:
        start_api_server(port=config.api_port)
        
    if args.mode in ["frontend", "both"]:
        start_streamlit_app(port=config.frontend_port)


def start_frontend() -> None:
    """Helper function to start the frontend only."""
    start_streamlit_app(port=config.frontend_port)


def start_api() -> None:
    """Helper function to start the API only."""
    start_api_server(port=config.api_port)


if __name__ == "__main__":
    main()
