import os
import time
import threading
import tkinter as tk
from tkinter import scrolledtext, ttk
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
OUTPUT_DIR = "ru_en_pro_lora"
FENCE = "`" * 3

class DeepTrainerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("✦ MiniCoder Deep Trainer • Прокачка RU + EN")
        self.root.geometry("820x600")
        self.root.configure(bg="#131314")

        self.is_paused = False
        self.stop_requested = False

        header = tk.Frame(root, bg="#1e1f20", height=54, padx=16)
        header.pack(fill=tk.X)
        header.pack_propagate(False)

        tk.Label(header, text="🚀 Автономное обучение: Русский (70%) + Английский (30%)",
                 fg="#e3e3e3", bg="#1e1f20", font=("Segoe UI", 12, "bold")).pack(side=tk.LEFT)

        self.status_lbl = tk.Label(header, text="● Автозапуск...", fg="#81c995", bg="#1e1f20",
                                   font=("Segoe UI", 10, "bold"))
        self.status_lbl.pack(side=tk.RIGHT)

        stats_frame = tk.Frame(root, bg="#1e1f20", padx=16, pady=14)
        stats_frame.pack(fill=tk.X, padx=20, pady=(14, 8))

        top_stats = tk.Frame(stats_frame, bg="#1e1f20")
        top_stats.pack(fill=tk.X, pady=(0, 8))

        self.percent_lbl = tk.Label(top_stats, text="0.0%", fg="#8ab4f8", bg="#1e1f20",
                                    font=("Segoe UI", 18, "bold"))
        self.percent_lbl.pack(side=tk.LEFT)

        self.step_lbl = tk.Label(top_stats, text="Шаг: 0 / 0  |  Loss: —  |  Осталось: —",
                                 fg="#e3e3e3", bg="#1e1f20", font=("Consolas", 11))
        self.step_lbl.pack(side=tk.RIGHT, pady=6)

        style = ttk.Style()
        style.theme_use("default")
        style.configure("Deep.Horizontal.TProgressbar", thickness=18, troughcolor="#28292a",
                        background="#81c995", bordercolor="#1e1f20", lightcolor="#81c995", darkcolor="#81c995")

        self.progress_bar = ttk.Progressbar(stats_frame, style="Deep.Horizontal.TProgressbar",
                                            orient=tk.HORIZONTAL, mode="determinate", maximum=100)
        self.progress_bar.pack(fill=tk.X)

        btn_frame = tk.Frame(root, bg="#131314", padx=20, pady=6)
        btn_frame.pack(fill=tk.X)

        self.pause_btn = tk.Button(btn_frame, text="⏸ Пауза", command=self.toggle_pause,
                                   bg="#2d2f31", fg="#fbbc04", font=("Segoe UI", 10, "bold"),
                                   relief=tk.FLAT, padx=14, pady=6, cursor="hand2")
        self.pause_btn.pack(side=tk.LEFT, padx=(0, 8))

        self.stop_btn = tk.Button(btn_frame, text="⏹ Стоп и сохранить", command=self.request_stop,
                                  bg="#2d2f31", fg="#f28b82", font=("Segoe UI", 10, "bold"),
                                  relief=tk.FLAT, padx=14, pady=6, cursor="hand2")
        self.stop_btn.pack(side=tk.RIGHT)

        log_frame = tk.Frame(root, bg="#131314", padx=20, pady=10)
        log_frame.pack(expand=True, fill=tk.BOTH)

        self.console = scrolledtext.ScrolledText(
            log_frame, wrap=tk.WORD, bg="#1e1f20", fg="#d4d4d4", font=("Consolas", 10),
            relief=tk.FLAT, padx=12, pady=10, state=tk.DISABLED
        )
        self.console.pack(expand=True, fill=tk.BOTH)
        self.console.tag_config("info", foreground="#8ab4f8")
        self.console.tag_config("good", foreground="#81c995", font=("Consolas", 10, "bold"))
        self.console.tag_config("warn", foreground="#fbbc04")

        # Стартуем автоматически через 1 секунду после открытия окна
        self.root.after(1000, lambda: threading.Thread(target=self.training_worker, daemon=True).start())

    def log(self, text, tag=None):
        def _write():
            self.console.config(state=tk.NORMAL)
            ts = time.strftime("%H:%M:%S")
            self.console.insert(tk.END, f"[{ts}] {text}\n", tag)
            self.console.see(tk.END)
            self.console.config(state=tk.DISABLED)
        self.root.after(0, _write)

    def toggle_pause(self):
        self.is_paused = not self.is_paused
        if self.is_paused:
            self.pause_btn.config(text="▶ Продолжить", bg="#fbbc04", fg="#131314")
            self.status_lbl.config(text="⏸ НА ПАУЗЕ", fg="#fbbc04")
            self.log("Пауза включена.", "warn")
        else:
            self.pause_btn.config(text="⏸ Пауза", bg="#2d2f31", fg="#fbbc04")
            self.status_lbl.config(text="● Идёт обучение...", fg="#81c995")
            self.log("Обучение продолжено.", "good")

    def request_stop(self):
        self.stop_requested = True
        self.is_paused = False
        self.log("Завершаем текущий шаг и сохраняем модель...", "warn")
    def training_worker(self):
        try:
            self.log(f"Загружаем {MODEL_NAME} с оптимизацией памяти под 4 ГБ VRAM...", "info")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True
            )
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_NAME,
                quantization_config=bnb_config,
                device_map="auto",
                use_kernels=False
            )
            model = prepare_model_for_kbit_training(model)
            model.gradient_checkpointing_enable()

            # Если уже есть сохранённый прогресс — продолжаем с него, иначе создаём новый LoRA
            if os.path.exists(os.path.join(OUTPUT_DIR, "adapter_config.json")):
                self.log(f"Найден прошлый прогресс в '{OUTPUT_DIR}', продолжаем обучение!", "good")
                model = PeftModel.from_pretrained(model, OUTPUT_DIR, is_trainable=True)
            else:
                lora_config = LoraConfig(
                    r=12,
                    lora_alpha=24,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                    lora_dropout=0.05,
                    bias="none",
                    task_type="CAUSAL_LM"
                )
                model = get_peft_model(model, lora_config)

            self.log("Скачиваем русские (3000) и английские (1200) диалоги...", "info")
            ru_ds = load_dataset("d0rj/alpaca-cleaned-ru", split="train[:3000]")
            en_ds = load_dataset("yahma/alpaca-cleaned", split="train[:1200]")

            # Живые двуязычные диалоги для закрепления естественного стиля без шаблонов
            live_pairs = [
                ("привет", "Привет! Что сегодня делаем — кодим или просто общаемся?"),
                ("как дела?", "Всё отлично, видеокарта в работе, готов помогать. Сам как?"),
                ("что такое fl studio?", "FL Studio — это студия для создания музыки и работы со звуком (DAW). В ней собирают биты в паттернах, прописывают мелодии в Piano Roll, сводят дорожки в микшере и вешают VST-плагины. Бесплатная демка работает без ограничения по времени, но открыть сохранённый проект можно только после покупки лицензии."),
                ("объясни простыми словами что такое нейросеть", "Если без заумных терминов — это программа из миллионов связанных между собой чисел-весов. Она не заучивает ответы наизусть, а находит закономерности в текстах или картинках и учится предсказывать правильный результат на новых примерах."),
                ("hi, how are you?", "Hey! Doing great, GPU is warmed up and ready. What are we building today?"),
                ("explain python list comprehension briefly", "It's a clean one-line way to build a new list from an existing iterable. For example: `[x * 2 for x in nums if x > 0]` filters positives and doubles them in one go."),
                ("напиши простой таймер на python", "Вот компактный секундомер в консоли:\n\n" + FENCE + "python\nimport time\n\nsec = int(input('Сколько секунд засечь? '))\nfor i in range(sec, 0, -1):\n    print(f'Осталось: {i} сек')\n    time.sleep(1)\nprint('Время вышло!')\n" + FENCE)
            ]

            sys_ru = "Ты живой, грамотный русский разработчик и умный собеседник. Пиши естественно, связно и по делу, без канцеляризмов и шаблонных фраз нейросетей."
            sys_en = "You are a smart, natural-sounding developer and assistant. Write clear, idiomatic English without robotic AI clichés."

            encoded_samples = list()

            # 1. Русский корпус (основной упор)
            for item in ru_ds:
                q = f"{item['instruction']}\n{item['input']}".strip() if item.get("input") else item["instruction"].strip()
                a = item["output"].strip()
                if len(q) + len(a) > 750:
                    continue
                msgs = [{"role": "system", "content": sys_ru}, {"role": "user", "content": q}, {"role": "assistant", "content": a}]
                text = tokenizer.apply_chat_template(msgs, tokenize=False)
                ids = tokenizer(text, truncation=True, max_length=256, padding="max_length", return_tensors="pt")["input_ids"].squeeze(0)
                encoded_samples.append(ids)

            # 2. Английский корпус (дополнительный)
            for item in en_ds:
                q = f"{item['instruction']}\n{item['input']}".strip() if item.get("input") else item["instruction"].strip()
                a = item["output"].strip()
                if len(q) + len(a) > 750:
                    continue
                msgs = [{"role": "system", "content": sys_en}, {"role": "user", "content": q}, {"role": "assistant", "content": a}]
                text = tokenizer.apply_chat_template(msgs, tokenize=False)
                ids = tokenizer(text, truncation=True, max_length=256, padding="max_length", return_tensors="pt")["input_ids"].squeeze(0)
                encoded_samples.append(ids)

            # 3. Закрепляем живой стиль (повторяем 35 раз)
            for _ in range(35):
                for q, a in live_pairs:
                    s_prompt = sys_en if q.isascii() else sys_ru
                    msgs = [{"role": "system", "content": s_prompt}, {"role": "user", "content": q}, {"role": "assistant", "content": a}]
                    text = tokenizer.apply_chat_template(msgs, tokenize=False)
                    ids = tokenizer(text, truncation=True, max_length=256, padding="max_length", return_tensors="pt")["input_ids"].squeeze(0)
                    encoded_samples.append(ids)

            class BilingualDataset(Dataset):
                def __init__(self, samples):
                    self.samples = samples
                def __len__(self):
                    return len(self.samples)
                def __getitem__(self, idx):
                    ids = self.samples[idx]
                    labels = ids.clone()
                    labels[labels == tokenizer.pad_token_id] = -100
                    return {"input_ids": ids, "labels": labels}

            loader = DataLoader(BilingualDataset(encoded_samples), batch_size=1, shuffle=True)
            EPOCHS = 2
            GRAD_ACCUM = 4
            total_steps = (len(loader) // GRAD_ACCUM) * EPOCHS

            optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=0.01)
            scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=40, num_training_steps=total_steps)

            self.log(f"Старт! Примеров: {len(encoded_samples)} | Эпох: {EPOCHS} | Всего шагов: {total_steps}", "good")
            self.root.after(0, lambda: self.status_lbl.config(text="● Идёт обучение RU+EN...", fg="#81c995"))

            model.train()
            global_step = 0
            start_time = time.time()
            paused_time = 0.0

            optimizer.zero_grad()
            for epoch in range(EPOCHS):
                if self.stop_requested:
                    break
                for step, batch in enumerate(loader):
                    if self.is_paused:
                        p_start = time.time()
                        while self.is_paused and not self.stop_requested:
                            time.sleep(0.2)
                        paused_time += (time.time() - p_start)

                    if self.stop_requested:
                        break

                    input_ids = batch["input_ids"].to("cuda")
                    labels = batch["labels"].to("cuda")

                    outputs = model(input_ids=input_ids, labels=labels)
                    loss = outputs.loss / GRAD_ACCUM
                    loss.backward()

                    if (step + 1) % GRAD_ACCUM == 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad()
                        global_step += 1

                        curr_loss = loss.item() * GRAD_ACCUM
                        pct = min(100.0, (global_step / max(total_steps, 1)) * 100)
                        elapsed = time.time() - start_time - paused_time
                        eta_min = ((total_steps - global_step) * (elapsed / max(global_step, 1))) / 60

                        self.root.after(0, self.update_ui_stats, pct, global_step, total_steps, curr_loss, eta_min)

                        if global_step % 10 == 0 or global_step == 1:
                            self.log(f"Эпоха {epoch+1}/{EPOCHS} | Шаг {global_step}/{total_steps} ({pct:.1f}%) | Loss: {curr_loss:.4f} | Осталось ~{eta_min:.0f} мин")

                        if global_step % 50 == 0:
                            model.save_pretrained(OUTPUT_DIR)
                            self.log(f"Автосохранение чекпоинта в '{OUTPUT_DIR}' (Шаг {global_step})", "good")

            model.save_pretrained(OUTPUT_DIR)
            self.log(f"ГОТОВО! Финальный двуязычный адаптер сохранён в '{OUTPUT_DIR}'.", "good")
            self.root.after(0, lambda: self.status_lbl.config(text="✔ Обучение завершено!", fg="#81c995"))

        except Exception as e:
            self.log(f"Ошибка: {e}", "warn")

    def update_ui_stats(self, pct, step, total, loss_val, eta_min):
        self.progress_bar["value"] = pct
        self.percent_lbl.config(text=f"{pct:.1f}%")
        self.step_lbl.config(text=f"Шаг: {step} / {total}  |  Loss: {loss_val:.4f}  |  Осталось: ~{eta_min:.0f} мин")

if __name__ == "__main__":
    root = tk.Tk()
    app = DeepTrainerApp(root)
    root.mainloop()
