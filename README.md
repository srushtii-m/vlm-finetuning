# SmolVLM-256M ChartQA Fine-Tuning

Fine-tuning SmolVLM-256M on the ChartQA dataset using streaming lazy loading for memory-efficient vision-language training. Trains in under 25 minutes on a 16GB GPU using less than 2GB VRAM.

## Overview

SmolVLM-256M is HuggingFace's most compact vision-language model at 256M parameters. This project fine-tunes it for chart question-answering using:
- **Streaming dataset loading** — data processed on-demand, never fully loaded into memory
- **LoRA + DoRA** via PEFT for parameter-efficient adaptation
- **BF16/FP16 mixed precision** with automatic hardware detection
- **Configurable presets** for 8GB, 12GB, and 16GB GPUs

## Quick Start

```bash
pip install -r requirements.txt

# Train with optimized defaults for 16GB GPU
python train_smolvlm_chartqa.py

# Test the fine-tuned model
python test_smolvlm_chartqa.py
```

## Training Options

```bash
# High-performance (16GB GPU)
python train_smolvlm_chartqa.py \
  --lora_r 24 --lora_alpha 48 \
  --batch_size 16 --memory_limit 14.0 \
  --learning_rate 0.001 --epochs 3

# Memory-constrained (8GB GPU)
python train_smolvlm_chartqa.py \
  --batch_size 8 --memory_limit 8.0 \
  --enable_gradient_checkpointing
```

## Configuration

### Training Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--batch_size` | 16 | Training batch size |
| `--memory_limit` | 14.0 | GPU memory limit in GB |
| `--learning_rate` | 0.001 | Learning rate |
| `--epochs` | 2 | Number of training epochs |
| `--max_steps` | 500 | Maximum training steps |
| `--lora_r` | 16 | LoRA rank |
| `--lora_alpha` | 32 | LoRA alpha scaling factor |
| `--mixed_precision` | bf16 | Precision mode (bf16/fp16/fp32) |

### GPU Presets

| Configuration | GPU Memory | Training Time |
|---------------|------------|---------------|
| High-performance | 12–14GB | 15–25 min |
| Balanced | 8–10GB | 20–30 min |
| Conservative | 4–6GB | 25–35 min |

See `config_example.json` for full preset configurations.

## Lazy Loading Implementation

Data is streamed and processed on-demand throughout training — no pre-loading:

```python
full_dataset = load_dataset(DATASET_ID, streaming=True)
raw_train = full_dataset["train"].take(train_size)
train_ds = raw_train.map(format_sample, keep_in_memory=False)
```

This keeps peak VRAM under 2GB regardless of dataset size.

## Results

Tested on 10 ChartQA validation samples after fine-tuning:
- **Accuracy**: 40% (4/10 correct)
- **Strengths**: Exact numerical matching, color recognition, basic categorical answers
- **Weaknesses**: Decimal handling, complex multi-series charts, year identification

## Technical Details

### LoRA Configuration

```python
LoraConfig(
    r=args.lora_r,
    lora_alpha=args.lora_alpha,
    lora_dropout=0.05,
    target_modules=['down_proj', 'o_proj', 'k_proj', 'q_proj',
                    'gate_proj', 'up_proj', 'v_proj'],
    use_dora=True,
    init_lora_weights="gaussian",
)
```

### Memory Management

```python
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
```

### Mixed Precision

Automatic BF16/FP16 fallback based on GPU compute capability:

```python
if args.mixed_precision == 'bf16':
    if bf16_supported():
        TRAINING_KW['bf16'] = True
    else:
        TRAINING_KW['fp16'] = True  # Fallback for older GPUs
```

## Hardware Requirements

| | Minimum | Recommended |
|--|---------|-------------|
| GPU VRAM | 4GB | 16GB |
| RAM | 8GB | 16GB+ |
| CUDA | 11.8+ | 12.1+ |
| Python | 3.8+ | 3.11 |

## What I Learned

- How vision-language models (VLMs) process multimodal inputs — images and text are tokenized and fused through a shared transformer
- Streaming datasets for fine-tuning: avoid loading the full dataset by processing examples lazily, which makes large dataset fine-tuning feasible on consumer hardware
- DoRA (Weight-Decomposed Low-Rank Adaptation) as an improvement over standard LoRA — separates magnitude and direction in weight updates for better generalization
- The gap between benchmark accuracy and real-world performance: 40% on chart QA reflects the difficulty of precise numerical reasoning even for fine-tuned models
- How to build evaluation pipelines for VLMs: running inference, extracting structured answers from generated text, and comparing against ground truth

## Tech Stack

Python · PyTorch · TRL · HuggingFace Transformers · PEFT · Datasets

## References

- [SmolVLM-256M Model Card](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct)
- [ChartQA Dataset](https://huggingface.co/datasets/HuggingFaceM4/ChartQA)
- [TRL Documentation](https://huggingface.co/docs/trl/index)
- [PEFT / LoRA Documentation](https://huggingface.co/docs/peft/index)
