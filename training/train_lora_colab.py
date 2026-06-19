# -*- coding: utf-8 -*-
"""
LoRA fine-tuning script for the portfolio chatbot.

This script is intended for Google Colab with a GPU runtime.
Colab notebook: https://colab.research.google.com/drive/1ImeK4hCbDbv1UHUTUjTEwFFpTYcnOc6n

Usage in Colab:
    !pip install -q unsloth transformers datasets trl peft accelerate bitsandbytes
    # Upload data1.json, then run the cells below.
"""

# %% Colab setup (run in notebook cells)
# !nvidia-smi
# !pip install -q unsloth
# !pip install -q transformers datasets trl peft accelerate bitsandbytes

from unsloth import FastLanguageModel
from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer

dataset = load_dataset(
    "json",
    data_files="data1.json",
    split="train",
)

print(dataset[0])
print("Total samples:", len(dataset))

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="Qwen/Qwen2.5-0.5B-Instruct",
    max_seq_length=2048,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
)


def formatting_func(example):
    return {
        "text": tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
        )
    }


dataset = dataset.map(formatting_func)
print(dataset[0]["text"])

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=2048,
    args=TrainingArguments(
        output_dir="outputs",
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=5,
        save_strategy="epoch",
        fp16=True,
    ),
)

trainer.train()

model.save_pretrained("checkpoint-68")
tokenizer.save_pretrained("checkpoint-68")

FastLanguageModel.for_inference(model)

messages = [
    {
        "role": "user",
        "content": "Who is Vipra Sharma? What is her experience",
    }
]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt",
).to(model.device)

outputs = model.generate(inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0]))
