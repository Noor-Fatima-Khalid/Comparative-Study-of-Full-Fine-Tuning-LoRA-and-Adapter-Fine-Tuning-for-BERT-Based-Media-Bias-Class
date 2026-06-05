# BERT + LoRA for Media Bias Detection

Fine-tuned `bert-base-uncased` with LoRA (Low-Rank Adaptation) on the [BABE dataset](https://huggingface.co/datasets/mediabiasgroup/BABE) for binary classification of biased vs. neutral news sentences.

## Results

| Epoch | Training Loss | Validation Loss |
|-------|--------------|-----------------|
| 1     | -            | 0.6355          |
| 2     | -            | 0.5492          |
| 3     | 0.6114       | 0.5329          |

## Dataset
**BABE** (Bias Annotations By Experts) — sentence-level media bias dataset with binary labels: biased (1) vs. neutral (0).

## LoRA Configuration
| Parameter       | Value              |
|-----------------|--------------------|
| r               | 4                  |
| lora_alpha      | 8                  |
| lora_dropout    | 0.1                |
| target_modules  | query, value       |
| bias            | none               |
| task_type       | SEQ_CLS            |

Only ~0.5% of model parameters were trained.
trainable params: 148994 || all params: 109632772 (LoRa)

## Training Setup

- **Base model**: bert-base-uncased  
- **Epochs**: 3  
- **Batch size**: 16  
- **Hardware**: Google Colab (T4 GPU)  
- **Library**: HuggingFace Transformers + PEFT  

## Usage
```python
from peft import PeftModel
from transformers import BertForSequenceClassification, AutoTokenizer, pipeline

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
base_model = BertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)
model = PeftModel.from_pretrained(base_model, "./lora-bert-propaganda")

pipe = pipeline("text-classification", model=model, tokenizer=tokenizer)
print(pipe("The senator voted in favor of the new climate bill."))
```

## What I Learned
- How LoRA freezes base model weights and trains only low-rank decomposition matrices A and B
- Why targeting Wq and Wv attention matrices is more parameter-efficient than training all layers
- How adapter-based fine-tuning differs from full fine-tuning
