"""
Database module for the application.
"""

import logging
from contextlib import contextmanager
from typing import Any, Generator, Optional

from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import Session, sessionmaker

from app.config import config

logger = logging.getLogger(__name__)

# Create SQLAlchemy engine
engine = create_engine(
    config.database.db_url,
    echo=config.database.echo_sql,
    connect_args={"check_same_thread": False} if config.database.db_url.startswith("sqlite") else {},
)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Create base class for models
Base = declarative_base()


@contextmanager
def get_db() -> Generator[Session, None, None]:
    """
    Context manager for database sessions.
    
    Yields:
        Session: Database session.
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception as e:
        logger.exception("Database error: %s", e)
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    """Initialize the database, creating all tables."""
    try:
        # Import models to ensure they're registered with Base
        from app.backend.models import Document, Model, ModelTrainingRun, SearchQuery
        
        Base.metadata.create_all(bind=engine)
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.exception("Failed to initialize database: %s", e)
        raise


def get_or_create(
    db: Session, model: Any, **kwargs: Any
) -> tuple[Any, bool]:
    """
    Get an existing record or create a new one if it doesn't exist.
    
    Args:
        db: Database session.
        model: SQLAlchemy model class.
        **kwargs: Fields to filter by and values for creation.
        
    Returns:
        Tuple containing the instance and a boolean indicating if it was created.
    """
    instance = db.query(model).filter_by(**kwargs).first()
    if instance:
        return instance, False
    
    instance = model(**kwargs)
    db.add(instance)
    db.commit()
    db.refresh(instance)
    return instance, True
