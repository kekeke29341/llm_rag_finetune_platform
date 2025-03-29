"""
Fine-tuning module for LLM models.
"""

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from sqlalchemy.orm import Session
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from app.backend.database import get_db
from app.config import config
from app.models.base import get_model_instance

logger = logging.getLogger(__name__)


class FineTuningDataset(Dataset):
    """Dataset for fine-tuning LLMs."""
    
    def __init__(
        self,
        data_path: str,
        tokenizer: Any,
        max_length: int = 512
    ):
        """
        Initialize the dataset.
        
        Args:
            data_path: Path to the data file.
            tokenizer: Tokenizer to use.
            max_length: Maximum sequence length.
        """
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Load data
        self.data = self._load_data()
    
    def _load_data(self) -> List[Dict[str, str]]:
        """
        Load data from file.
        
        Returns:
            List of examples.
        """
        data = []
        
        file_extension = os.path.splitext(self.data_path)[1].lower()
        
        try:
            if file_extension == ".jsonl":
                # JSONL format, one JSON object per line
                with open(self.data_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            example = json.loads(line)
                            data.append(example)
            
            elif file_extension == ".json":
                # JSON format, array of objects
                with open(self.data_path, "r", encoding="utf-8") as f:
                    file_data = json.load(f)
                    
                    if isinstance(file_data, list):
                        data = file_data
                    elif isinstance(file_data, dict) and "examples" in file_data:
                        data = file_data["examples"]
                    else:
                        raise ValueError("JSON file should contain an array of examples or an object with 'examples' key")
            
            elif file_extension == ".csv":
                # CSV format
                import csv
                
                with open(self.data_path, "r", encoding="utf-8", newline="") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        data.append(row)
            
            else:
                raise ValueError(f"Unsupported file format: {file_extension}")
            
            # Validate data
            for example in data:
                if "input" not in example and "instruction" not in example:
                    raise ValueError("Each example must have 'input' or 'instruction' field")
                if "output" not in example and "response" not in example:
                    raise ValueError("Each example must have 'output' or 'response' field")
            
            # Normalize field names
            normalized_data = []
            for example in data:
                normalized = {
                    "input": example.get("input") or example.get("instruction") or "",
                    "output": example.get("output") or example.get("response") or ""
                }
                normalized_data.append(normalized)
            
            return normalized_data
        
        except Exception as e:
            logger.exception(f"Error loading data from {self.data_path}: {e}")
            raise
    
    def __len__(self) -> int:
        """Get dataset length."""
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a dataset item."""
        example = self.data[idx]
        
        # Format as instruction
        text = f"Instruction: {example['input']}\nResponse: {example['output']}"
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        
        # Remove batch dimension
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        
        # Add labels (same as input_ids for causal LM)
        item["labels"] = item["input_ids"].clone()
        
        return item


def prepare_model_for_training(
    model_id: int,
    output_path: str,
    use_peft: bool = True,
    peft_method: str = "lora",
    use_quantization: bool = False,
    quantization_bits: int = 8
) -> Tuple[Any, Any]:
    """
    Prepare a model for fine-tuning.
    
    Args:
        model_id: Model ID.
        output_path: Path to save the model.
        use_peft: Whether to use PEFT.
        peft_method: PEFT method.
        use_quantization: Whether to use quantization.
        quantization_bits: Number of quantization bits.
        
    Returns:
        Tuple of (model, tokenizer).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    # Get model instance
    base_model = get_model_instance(model_id)
    model_name = base_model.model_name
    
    logger.info(f"Preparing model {model_name} for training")
    
    # Determine device
    device = config.training.device
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA not available, falling back to CPU")
        device = "cpu"
    
    # Create output directory
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Add pad token if necessary
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model with appropriate configuration
    if use_quantization and device == "cuda":
        try:
            import bitsandbytes as bnb
            
            logger.info(f"Loading {model_name} with {quantization_bits}-bit quantization")
            
            if quantization_bits == 4:
                # 4-bit quantization
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    device_map=device,
                    load_in_4bit=True,
                    torch_dtype=torch.bfloat16
                )
            else:
                # 8-bit quantization
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    device_map=device,
                    load_in_8bit=True,
                    torch_dtype=torch.float16
                )
        
        except ImportError:
            logger.warning("bitsandbytes not installed, proceeding without quantization")
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map=device if device == "cuda" else None,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32
            )
    
    else:
        # No quantization
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=device if device == "cuda" else None,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        )
    
    # Apply PEFT if requested
    if use_peft:
        try:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
            
            logger.info(f"Applying PEFT method: {peft_method}")
            
            # Prepare model for k-bit training if quantized
            if use_quantization and device == "cuda":
                model = prepare_model_for_kbit_training(model)
            
            # Apply LoRA
            if peft_method == "lora":
                peft_config = LoraConfig(
                    r=config.training.lora_r,
                    lora_alpha=config.training.lora_alpha,
                    lora_dropout=config.training.lora_dropout,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]
                )
                
                model = get_peft_model(model, peft_config)
            
            # TODO: Add other PEFT methods if needed
            
            model.print_trainable_parameters()
        
        except ImportError:
            logger.warning("PEFT library not installed, proceeding without PEFT")
    
    # Move model to device if not using device_map
    if device == "cpu":
        model.to(device)
    
    return model, tokenizer


def train_model(
    model,
    tokenizer,
    train_dataset,
    val_dataset=None,
    output_path="./output",
    learning_rate=2e-5,
    num_epochs=3,
    batch_size=8,
    weight_decay=0.01,
    gradient_accumulation_steps=1,
    max_grad_norm=1.0,
    use_wandb=False
):
    """
    Train a model with the given dataset.
    
    Args:
        model: Model to train.
        tokenizer: Tokenizer to use.
        train_dataset: Training dataset.
        val_dataset: Validation dataset.
        output_path: Path to save the model.
        learning_rate: Learning rate.
        num_epochs: Number of epochs.
        batch_size: Batch size.
        weight_decay: Weight decay.
        gradient_accumulation_steps: Gradient accumulation steps.
        max_grad_norm: Maximum gradient norm.
        use_wandb: Whether to use Weights & Biases for tracking.
        
    Returns:
        Training metrics.
    """
    from transformers import get_linear_schedule_with_warmup
    
    logger.info("Starting training")
    
    # Initialize wandb if requested
    if use_wandb and config.training.wandb_api_key:
        try:
            import wandb
            
            wandb.login(key=config.training.wandb_api_key)
            wandb.init(
                project=config.training.wandb_project,
                name=f"finetune_{datetime.now().strftime('%Y%m%d%H%M%S')}",
                config={
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                    "num_epochs": num_epochs,
                    "weight_decay": weight_decay
                }
            )
        except ImportError:
            logger.warning("wandb not installed, proceeding without tracking")
            use_wandb = False
    
    # Create data loaders
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )
    
    val_dataloader = None
    if val_dataset:
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False
        )
    
    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    
    # Learning rate scheduler
    total_steps = len(train_dataloader) * num_epochs // gradient_accumulation_steps
    warmup_steps = int(0.1 * total_steps)
    
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    # Training loop
    device = next(model.parameters()).device
    model.train()
    
    # Metrics tracking
    metrics = {
        "loss": []
    }
    
    for epoch in range(num_epochs):
        epoch_loss = 0
        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for step, batch in enumerate(progress_bar):
            # Move batch to device
            batch = {k: v.to(device) for k, v in batch.items()}
            
            # Forward pass
            outputs = model(**batch)
            loss = outputs.loss
            
            # Scale loss for gradient accumulation
            loss = loss / gradient_accumulation_steps
            
            # Backward pass
            loss.backward()
            
            # Update model parameters if gradient accumulation is done
            if (step + 1) % gradient_accumulation_steps == 0:
                # Clip gradients
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                
                # Update parameters
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            
            # Track metrics
            epoch_loss += loss.item() * gradient_accumulation_steps
            progress_bar.set_postfix({"loss": loss.item() * gradient_accumulation_steps})
            
            # Track with wandb
            if use_wandb and (step + 1) % 10 == 0:
                wandb.log({
                    "train/loss": loss.item() * gradient_accumulation_steps,
                    "train/learning_rate": scheduler.get_last_lr()[0]
                })
        
        # Compute epoch average loss
        epoch_loss /= len(train_dataloader)
        metrics["loss"].append(epoch_loss)
        
        logger.info(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}")
        
        # Evaluate on validation set
        if val_dataloader:
            val_loss = evaluate_model(model, val_dataloader, device)
            logger.info(f"Validation Loss: {val_loss:.4f}")
            
            if use_wandb:
                wandb.log({
                    "val/loss": val_loss,
                    "epoch": epoch + 1
                })
        
        # Save checkpoint
        checkpoint_dir = os.path.join(output_path, f"checkpoint-{epoch+1}")
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        model.save_pretrained(checkpoint_dir)
        tokenizer.save_pretrained(checkpoint_dir)
    
    # Save final model
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    
    # Evaluate final model if validation set available
    if val_dataloader:
        metrics["eval"] = evaluate_model(model, val_dataloader, device, compute_metrics=True)
    
    # Close wandb
    if use_wandb:
        wandb.finish()
    
    return metrics


def evaluate_model(
    model,
    dataloader,
    device,
    compute_metrics=False
) -> Union[float, Dict[str, float]]:
    """
    Evaluate a model on a dataset.
    
    Args:
        model: Model to evaluate.
        dataloader: Data loader.
        device: Device to use.
        compute_metrics: Whether to compute additional metrics.
        
    Returns:
        Evaluation loss or metrics dictionary.
    """
    model.eval()
    total_loss = 0
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Move batch to device
            batch = {k: v.to(device) for k, v in batch.items()}
            
            # Forward pass
            outputs = model(**batch)
            loss = outputs.loss
            
            # Track loss
            total_loss += loss.item()
            
            # Track predictions and labels for metrics
            if compute_metrics:
                logits = outputs.logits
                preds = torch.argmax(logits, dim=-1)
                
                # Mask out padding
                mask = batch["attention_mask"] == 1
                masked_preds = preds[mask].cpu().numpy()
                masked_labels = batch["labels"][mask].cpu().numpy()
                
                all_preds.extend(masked_preds)
                all_labels.extend(masked_labels)
    
    # Compute average loss
    avg_loss = total_loss / len(dataloader)
    
    # Return just loss if no additional metrics requested
    if not compute_metrics:
        return avg_loss
    
    # Compute additional metrics
    metrics = {
        "loss": avg_loss
    }
    
    try:
        import evaluate
        
        # Compute accuracy
        accuracy_metric = evaluate.load("accuracy")
        accuracy = accuracy_metric.compute(predictions=all_preds, references=all_labels)
        metrics["accuracy"] = accuracy["accuracy"]
        
        # TODO: Add more relevant metrics for text generation
        
    except ImportError:
        logger.warning("evaluate package not installed, skipping additional metrics")
    
    return metrics


def quantize_model(model, output_path, bits=8):
    """
    Quantize a model to reduce its size.
    
    Args:
        model: Model to quantize.
        output_path: Path to save the quantized model.
        bits: Number of bits for quantization.
        
    Returns:
        Path to the quantized model.
    """
    try:
        from optimum.onnx import ORTQuantizer
        from optimum.onnx.configuration import AutoQuantizationConfig
        
        logger.info(f"Quantizing model to {bits} bits")
        
        # Create quantized directory
        quantized_path = os.path.join(output_path, "quantized")
        os.makedirs(quantized_path, exist_ok=True)
        
        # Export model to ONNX
        from transformers.onnx import export
        
        # TODO: Implement proper ONNX export and quantization
        
        return quantized_path
    
    except ImportError:
        logger.warning("optimum package not installed, skipping quantization")
        return output_path


def start_training(
    training_run_id: int,
    base_model_id: int,
    finetuned_model_id: int,
    db: Optional[Session] = None
) -> None:
    """
    Start a training run.
    
    Args:
        training_run_id: Training run ID.
        base_model_id: Base model ID.
        finetuned_model_id: Fine-tuned model ID.
        db: Optional database session.
    """
    # Get database session if not provided
    close_db = False
    if db is None:
        db = next(get_db())
        close_db = True
    
    try:
        from app.backend.models import ModelTrainingRun, Model
        
        # Get training run
        training_run = db.query(ModelTrainingRun).filter(ModelTrainingRun.id == training_run_id).first()
        
        if not training_run:
            logger.error(f"Training run {training_run_id} not found")
            return
        
        # Get base model
        base_model_db = db.query(Model).filter(Model.id == base_model_id).first()
        
        if not base_model_db:
            logger.error(f"Base model {base_model_id} not found")
            training_run.status = "failed"
            db.commit()
            return
        
        # Get fine-tuned model
        finetuned_model_db = db.query(Model).filter(Model.id == finetuned_model_id).first()
        
        if not finetuned_model_db:
            logger.error(f"Fine-tuned model {finetuned_model_id} not found")
            training_run.status = "failed"
            db.commit()
            return
        
        # Update training run status and start time
        training_run.status = "running"
        training_run.start_time = datetime.now()
        db.commit()
        
        logger.info(f"Starting training run {training_run_id} for model {finetuned_model_db.name}")
        
        try:
            # Create output path
            model_output_path = os.path.join(
                config.model.local_model_dir,
                finetuned_model_db.name
            )
            
            # Prepare model and tokenizer
            model, tokenizer = prepare_model_for_training(
                base_model_id,
                model_output_path,
                use_peft=training_run.use_peft,
                peft_method=training_run.peft_method,
                use_quantization=training_run.use_quantization,
                quantization_bits=training_run.quantization_bits
            )
            
            # Prepare dataset
            train_dataset = FineTuningDataset(
                training_run.training_data_path,
                tokenizer,
                max_length=512  # TODO: Make configurable
            )
            
            # Split dataset into train and validation
            validation_size = int(len(train_dataset) * (1 - config.training.train_test_split))
            
            if validation_size > 0:
                from torch.utils.data import random_split
                
                train_size = len(train_dataset) - validation_size
                train_dataset, val_dataset = random_split(
                    train_dataset,
                    [train_size, validation_size]
                )
            else:
                val_dataset = None
            
            # Train model
            training_metrics = train_model(
                model,
                tokenizer,
                train_dataset,
                val_dataset,
                output_path=model_output_path,
                learning_rate=training_run.learning_rate,
                num_epochs=training_run.num_epochs,
                batch_size=training_run.batch_size,
                use_wandb=config.training.use_wandb
            )
            
            # Quantize model if requested
            if training_run.use_quantization:
                quantized_path = quantize_model(
                    model,
                    model_output_path,
                    bits=training_run.quantization_bits
                )
            
            # Update model path
            finetuned_model_db.model_path = model_output_path
            
            # Update training run status, end time, and metrics
            training_run.status = "completed"
            training_run.end_time = datetime.now()
            training_run.metrics = json.dumps(training_metrics)
            
            db.commit()
            
            logger.info(f"Training run {training_run_id} completed successfully")
        
        except Exception as e:
            logger.exception(f"Error during training run {training_run_id}: {e}")
            
            # Update training run status
            training_run.status = "failed"
            training_run.end_time = datetime.now()
            db.commit()
    
    except Exception as e:
        logger.exception(f"Error starting training run {training_run_id}: {e}")
    
    finally:
        if close_db:
            db.close()
