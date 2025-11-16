# LoRA Fine-tuning Project

## Overview
This project demonstrates parameter-efficient fine-tuning using LoRA (Low-Rank Adaptation) on the BLOOMZ-560M language model. The code is organized following industry standards with modular functions, proper separation of concerns, and clear documentation.

## Project Structure

```
lora_tuning_peft/
├── train.py                 # Main training script
├── README.md               # This file
└── peft_lab_outputs/       # Training outputs and saved models
    └── lora_model/         # Saved LoRA adapter weights
```

## Key Components

### 1. Model Loading (`load_model_and_tokenizer`)
- **Model**: `bigscience/bloomz-560m` (multilingual, instruction-tuned causal language model)
- Loads both the tokenizer and foundation model from HuggingFace

### 2. Text Generation (`generate_text`)
- Generates text from a model with configurable parameters
- Parameters: `max_new_tokens`, `repetition_penalty`, `early_stopping`
- Used for both baseline and fine-tuned model inference

### 3. Dataset Preparation (`load_and_prepare_dataset`)
- **Dataset**: `fka/awesome-chatgpt-prompts` (ChatGPT-style prompts)
- Tokenizes the prompt field
- Uses a configurable subset (default: 50 samples) for demonstration
- Removes unnecessary columns for language modeling

### 4. LoRA Configuration (`create_lora_config`)
- **Rank (r)**: 4 - controls the number of trainable parameters
- **Alpha**: 1 - scaling factor for LoRA updates
- **Target Modules**: `["query_key_value"]` - applies LoRA to attention layers
- **Dropout**: 0.05 - regularization
- **Task Type**: CAUSAL_LM (causal language modeling)

### 5. Training (`train_model`)
- **Training Arguments**:
  - Auto batch size detection
  - Learning rate: 3e-2 (higher than typical due to few trainable parameters)
  - Epochs: 2
  - CPU training (for small models)
- Uses HuggingFace Trainer with DataCollatorForLanguageModeling
- Outputs saved to `peft_lab_outputs/` directory

### 6. Model Saving & Loading
- `save_model`: Saves LoRA adapter weights to `peft_lab_outputs/lora_model/`
- `load_finetuned_model`: Loads the fine-tuned adapter on top of the foundation model
- Sets model to inference mode (non-trainable)

## Usage

Run the training script:

```bash
python train.py
```

The script will:
1. Load the pre-trained model
2. Test baseline model performance
3. Prepare the training dataset
4. Configure and apply LoRA adapters
5. Train the model
6. Save the fine-tuned adapter
7. Load and test the fine-tuned model

## Configuration

All configuration constants are defined at the top of `train.py`:

- `MODEL_NAME`: Pre-trained model to use
- `DATASET_NAME`: Training dataset
- `LORA_R`, `LORA_ALPHA`, `LORA_DROPOUT`: LoRA hyperparameters
- `LEARNING_RATE`, `NUM_EPOCHS`: Training hyperparameters
- `TRAIN_SAMPLE_SIZE`: Number of training samples

## Workflow
1. Load pre-trained model → 2. Test baseline → 3. Prepare dataset → 4. Configure LoRA → 5. Train adapters → 6. Save model → 7. Load & test fine-tuned model

## Benefits of LoRA
- **Parameter Efficiency**: Only trains a small fraction of model parameters
- **Memory Efficient**: Requires less GPU/CPU memory than full fine-tuning
- **Modular**: Adapter weights can be saved/loaded separately from the base model
- **Fast Training**: Fewer parameters mean faster training iterations

## Code Organization

The code follows industry best practices:
- ✅ Modular functions with single responsibilities
- ✅ Configuration constants at the top
- ✅ Type hints for better code clarity
- ✅ Comprehensive docstrings
- ✅ Main function with `if __name__ == "__main__"` guard
- ✅ Organized imports (standard library, third-party, local)
- ✅ Clear separation of concerns

