"""
Original file is located at
    https://colab.research.google.com/drive/1oI1eDs3tm8MFAYfmql6H-QOL4t_-ZP8y
"""

# Requirements
pip install transformers peft evaluate dataset torchao --upgrade -q

# Load Dataset
from datasets import load_dataset
dataset = load_dataset("mediabiasgroup/BABE")
print(dataset)
print(dataset["train"][0])

# Tokenize
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)

tokenized = dataset.map(tokenize, batched=True)
tokenized = tokenized.rename_column("label", "labels")

tokenized = tokenized.remove_columns(
    [col for col in tokenized["train"].column_names
     if col not in ["input_ids", "attention_mask", "labels"]]
)

# Configure LoRa
from peft import LoraConfig, TaskType, get_peft_model
from transformers import BertForSequenceClassification

lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=4,
    lora_alpha=8,
    lora_dropout=0.1,
    target_modules=["query", "value"],
    bias="none",
)

model = BertForSequenceClassification.from_pretrained(
    'bert-base-uncased',
    num_labels=2
)

lora_model = get_peft_model(model, lora_config)

def count_parameters(model):
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    return trainable_params, all_params, 100 * trainable_params / all_params

trainable_params, all_params, trainable_percentage = count_parameters(lora_model)
print(f"trainable params: {trainable_params} || all params: {all_params} || trainable%: {trainable_percentage:.4f}%")

# Train
import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

from transformers import TrainingArguments, Trainer

args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    remove_unused_columns=False,
)

trainer = Trainer(
    model=lora_model,
    args=args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["test"],
)

trainer.train()

# Evaluate
trainer.evaluate()

# inference
from transformers import pipeline

pipe = pipeline(
    "text-classification",
    model=lora_model,
    tokenizer=tokenizer,
    device=0
)

test_sentences = [
    "The enemy is weak and our victory is inevitable.",         # likely propaganda
    "The bill was passed by a majority vote in parliament.",    # likely neutral
    "We need to protect our traditional family values.",
    "People's party has destroyed this state!"
]

for s in test_sentences:
    result = pipe(s)
    label = result[0]["label"]
    score = result[0]["score"]

    verdict = "Neutral" if label == "LABEL_0" else "Propaganda"
    print(f"{verdict} ({score:.2f}) | {s[:60]}")

lora_model.save_pretrained("./lora-bert-propaganda")
tokenizer.save_pretrained("./lora-bert-propaganda")

import shutil
shutil.make_archive("/content/lora-bert-propaganda", "zip", "/content/lora-bert-propaganda")
