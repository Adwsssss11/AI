import os
import json
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, PeftModel

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
OUTPUT_DIR = "cloud_lora"
STATE_FILE = os.path.join(OUTPUT_DIR, "train_state.json")

print("Загружаем токенизатор и компактную модель на CPU GitHub...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True
)

start_step = 0
if os.path.exists(OUTPUT_DIR) and os.path.exists(os.path.join(OUTPUT_DIR, "adapter_config.json")):
    print(f"Найден прошлый прогресс в '{OUTPUT_DIR}', продолжаем обучение!")
    model = PeftModel.from_pretrained(model, OUTPUT_DIR, is_trainable=True)
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            start_step = json.load(f).get("step", 0)
else:
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)

samples = [
    {"text": "<|im_start|>system\nТы живой, грамотный русский разработчик и умный собеседник.<|im_end|>\n<|im_start|>user\nПривет! Кто ты?<|im_end|>\n<|im_start|>assistant\nПривет! Я MiniCoder AI — локальный двуязычный ассистент, обученный на серверах GitHub.<|im_end|>"},
    {"text": "<|im_start|>system\nТы живой, грамотный русский разработчик.<|im_end|>\n<|im_start|>user\nНапиши быструю сортировку на Python.<|im_end|>\n<|im_start|>assistant\n```python\ndef quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n```<|im_end|>"},
    {"text": "<|im_start|>system\nYou are a helpful bilingual coding assistant.<|im_end|>\n<|im_start|>user\nHow do I reverse a string in Python?<|im_end|>\n<|im_start|>assistant\nUse slicing: `reversed_str = text[::-1]`.<|im_end|>"},
    {"text": "<|im_start|>system\nТы живой, грамотный русский разработчик.<|im_end|>\n<|im_start|>user\nОбъясни простыми словами, что такое LoRA.<|im_end|>\n<|im_start|>assistant\nLoRA — это лёгкий адаптер поверх основной нейросети. Мы не переписываем миллиарды её параметров, а дообучаем лишь крошечные матрицы, благодаря чему модель быстро запоминает новый стиль и знания.<|im_end|>"}
] * 15

dataset = Dataset.from_list(samples)
def tokenize_fn(batch):
    return tokenizer(batch["text"], truncation=True, max_length=256)

tokenized_ds = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])

steps_per_run = 30
args = TrainingArguments(
    output_dir="./tmp_out",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=2,
    max_steps=steps_per_run,
    learning_rate=2e-4,
    logging_steps=5,
    save_strategy="no",
    report_to="none",
    use_cpu=True
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_ds,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
)

print(f"Начинаем облачное обучение (прошлый прогресс: {start_step} шагов)...")
trainer.train()

os.makedirs(OUTPUT_DIR, exist_ok=True)
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

total_steps = start_step + steps_per_run
with open(STATE_FILE, "w", encoding="utf-8") as f:
    json.dump({"step": total_steps}, f)

print(f"Готово! Адаптер сохранён в '{OUTPUT_DIR}'. Всего накоплено шагов: {total_steps}.")
