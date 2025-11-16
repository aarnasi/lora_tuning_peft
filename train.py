"""
LoRA Fine-tuning Script for Language Models

This script demonstrates parameter-efficient fine-tuning using LoRA (Low-Rank Adaptation)
on the BLOOMZ-560M model with ChatGPT-style prompts.
"""

import os
from typing import Dict, Any

import transformers
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)

# Configuration Constants
MODEL_NAME = "bigscience/bloomz-560m"
DATASET_NAME = "fka/awesome-chatgpt-prompts"
OUTPUT_DIR = "./peft_lab_outputs"
LORA_MODEL_DIR = "lora_model"

# LoRA Configuration
LORA_R = 4
LORA_ALPHA = 1
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["query_key_value"]

# Training Configuration
LEARNING_RATE = 3e-2
NUM_EPOCHS = 2
TRAIN_SAMPLE_SIZE = 50
USE_CPU = True

# Generation Configuration
MAX_NEW_TOKENS = 50
REPETITION_PENALTY = 1.5


def load_model_and_tokenizer(model_name: str = MODEL_NAME):
    """
    Load the pre-trained model and tokenizer from HuggingFace.
    
    Args:
        model_name: Name of the model to load
        
    Returns:
        Tuple of (tokenizer, model)
    """
    print(f"Loading model and tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    return tokenizer, model


def generate_text(
    model: Any,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
    repetition_penalty: float = REPETITION_PENALTY,
) -> str:
    """
    Generate text from the model using the provided prompt.
    
    Args:
        model: The language model to use for generation
        tokenizer: Tokenizer for encoding/decoding
        prompt: Input text prompt
        max_new_tokens: Maximum number of tokens to generate
        repetition_penalty: Penalty for token repetition
        
    Returns:
        Generated text as a string
    """
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
        early_stopping=True,
        eos_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return decoded[0] if decoded else ""


def load_and_prepare_dataset(
    dataset_name: str,
    tokenizer: AutoTokenizer,
    sample_size: int = TRAIN_SAMPLE_SIZE,
) -> Any:
    """
    Load and prepare the training dataset.
    
    Args:
        dataset_name: Name of the dataset to load
        tokenizer: Tokenizer for encoding the dataset
        sample_size: Number of samples to use for training
        
    Returns:
        Prepared dataset
    """
    print(f"Loading dataset: {dataset_name}")
    data = load_dataset(dataset_name)
    
    # Tokenize the prompt field
    print("Tokenizing dataset...")
    data = data.map(
        lambda samples: tokenizer(samples["prompt"]), batched=True
    )
    
    # Select training subset
    train_sample = data["train"].select(range(sample_size))
    
    # Remove unnecessary columns
    train_sample = train_sample.remove_columns("act")
    
    print(f"Dataset prepared: {len(train_sample)} samples")
    return train_sample


def create_lora_config(
    r: int = LORA_R,
    alpha: int = LORA_ALPHA,
    dropout: float = LORA_DROPOUT,
    target_modules: list = None,
) -> LoraConfig:
    """
    Create LoRA configuration for parameter-efficient fine-tuning.
    
    Args:
        r: Rank of the LoRA matrices
        alpha: Scaling factor for LoRA updates
        dropout: Dropout rate for regularization
        target_modules: List of module names to apply LoRA to
        
    Returns:
        LoRA configuration object
    """
    if target_modules is None:
        target_modules = LORA_TARGET_MODULES
        
    config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=target_modules,
        lora_dropout=dropout,
        bias="lora_only",
        task_type="CAUSAL_LM",
    )
    return config


def train_model(
    model: Any,
    tokenizer: AutoTokenizer,
    train_dataset: Any,
    output_dir: str = OUTPUT_DIR,
    learning_rate: float = LEARNING_RATE,
    num_epochs: int = NUM_EPOCHS,
    use_cpu: bool = USE_CPU,
) -> Trainer:
    """
    Train the model with LoRA adapters.
    
    Args:
        model: The model to train
        tokenizer: Tokenizer for data collation
        train_dataset: Training dataset
        output_dir: Directory to save training outputs
        learning_rate: Learning rate for training
        num_epochs: Number of training epochs
        use_cpu: Whether to use CPU for training
        
    Returns:
        Trained Trainer object
    """
    print("Setting up training...")
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        auto_find_batch_size=True,
        learning_rate=learning_rate,
        num_train_epochs=num_epochs,
        use_cpu=use_cpu,
    )
    
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )
    
    print("Starting training...")
    trainer.train()
    print("Training completed!")
    
    return trainer


def save_model(trainer: Trainer, output_dir: str, model_dir: str = LORA_MODEL_DIR):
    """
    Save the fine-tuned LoRA adapter weights.
    
    Args:
        trainer: Trained Trainer object
        output_dir: Base output directory
        model_dir: Subdirectory name for the model
    """
    model_path = os.path.join(output_dir, model_dir)
    print(f"Saving model to: {model_path}")
    trainer.model.save_pretrained(model_path)
    print("Model saved successfully!")


def load_finetuned_model(
    base_model: Any,
    model_path: str,
    is_trainable: bool = False,
) -> PeftModel:
    """
    Load the fine-tuned LoRA adapter on top of the base model.
    
    Args:
        base_model: Original foundation model
        model_path: Path to saved LoRA adapter
        is_trainable: Whether the model should be trainable
        
    Returns:
        Model with LoRA adapters loaded
    """
    print(f"Loading fine-tuned model from: {model_path}")
    model = PeftModel.from_pretrained(
        base_model,
        model_path,
        is_trainable=is_trainable,
    )
    return model


def main():
    """Main execution function."""
    # Load model and tokenizer
    tokenizer, foundation_model = load_model_and_tokenizer()
    
    # Test baseline model
    print("\n" + "=" * 60)
    print("BASELINE MODEL OUTPUT")
    print("=" * 60)
    test_prompt = "I want you to act as a motivational coach. "
    baseline_output = generate_text(
        foundation_model, tokenizer, test_prompt
    )
    print(baseline_output)
    
    # Prepare dataset
    print("\n" + "=" * 60)
    print("PREPARING DATASET")
    print("=" * 60)
    train_dataset = load_and_prepare_dataset(DATASET_NAME, tokenizer)
    
    # Create LoRA configuration
    print("\n" + "=" * 60)
    print("CONFIGURING LoRA")
    print("=" * 60)
    lora_config = create_lora_config()
    peft_model = get_peft_model(foundation_model, lora_config)
    peft_model.print_trainable_parameters()
    
    # Train model
    print("\n" + "=" * 60)
    print("TRAINING")
    print("=" * 60)
    trainer = train_model(
        peft_model,
        tokenizer,
        train_dataset,
    )
    
    # Save model
    print("\n" + "=" * 60)
    print("SAVING MODEL")
    print("=" * 60)
    save_model(trainer, OUTPUT_DIR)
    
    # Load and test fine-tuned model
    print("\n" + "=" * 60)
    print("FINE-TUNED MODEL OUTPUT")
    print("=" * 60)
    lora_model_path = os.path.join(OUTPUT_DIR, LORA_MODEL_DIR)
    loaded_model = load_finetuned_model(foundation_model, lora_model_path)
    finetuned_output = generate_text(loaded_model, tokenizer, test_prompt)
    print(finetuned_output)
    
    print("\n" + "=" * 60)
    print("PROCESS COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()

