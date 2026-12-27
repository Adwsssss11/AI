import os
import re
import time
import random
import asyncio
import threading
import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
import tkinter as tk
from tkinter import scrolledtext, filedialog
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, BitsAndBytesConfig
from peft import PeftModel
import soundfile as sf
import edge_tts
import pyttsx3
import pygame
import pygame._sdl2.audio as sdl2_audio

# === 1. НАСТРОЙКИ МОДЕЛИ И АДАПТЕРА ===
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
LORA_DIR = "ru_en_pro_lora"
device = "cuda" if torch.cuda.is_available() else "cpu"
TICK = chr(96)
FENCE = TICK * 3

print(f"Загружаем {MODEL_NAME} на {device.upper()}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)

if device == "cuda":
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        use_kernels=False,
        local_files_only=True
    )
else:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,
        use_kernels=False,
        local_files_only=True
    ).to("cpu")

if os.path.exists(LORA_DIR):
    model = PeftModel.from_pretrained(model, LORA_DIR)
    print(f"Прокачанный двуязычный адаптер '{LORA_DIR}' успешно подключен!")
# === 2. ОЗВУЧКА И БЫСТРОЕ КЛОНИРОВАНИЕ ГОЛОСА ИЗ ФАЙЛА ===
ONLINE_VOICES = {
    "Дмитрий (Мужской RU • Популярный)": "ru-RU-DmitryNeural",
    "Светлана (Женский RU • Мягкий)": "ru-RU-SvetlanaNeural",
    "Кристофер (Мужской EN • Живой)": "en-US-ChristopherNeural",
    "Эмма (Женский EN • Естественный)": "en-US-EmmaNeural",
    "Гай (Мужской EN • Диктор)": "en-US-GuyNeural"
}

_xtts_model = None
_cached_speaker_path = ""
_cached_latents = None
_current_mixer_device = None

def get_xtts_model():
    global _xtts_model
    if _xtts_model is None:
        from TTS.api import TTS
        print("Прогреваем нейросеть клонирования голоса XTTS-v2...")
        _xtts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")
    return _xtts_model

def get_audio_devices():
    try:
        pygame.mixer.init()
        devices = list(sdl2_audio.get_audio_device_names(False))
        pygame.mixer.quit()
        return ["По умолчанию (Системное)"] + devices
    except Exception:
        return ["По умолчанию (Системное)"]

def _speak_offline_windows(clean_text):
    engine = pyttsx3.init()
    engine.setProperty("rate", 175)
    engine.say(clean_text)
    engine.runAndWait()

def _play_audio_file(filepath, device_name):
    global _current_mixer_device
    if not pygame.mixer.get_init() or _current_mixer_device != device_name:
        if pygame.mixer.get_init():
            pygame.mixer.quit()
        if device_name and device_name != "По умолчанию (Системное)":
            pygame.mixer.init(devicename=device_name)
        else:
            pygame.mixer.init()
        _current_mixer_device = device_name

    pygame.mixer.music.load(filepath)
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        time.sleep(0.05)
    pygame.mixer.music.unload()

def play_voice_or_file(text, mode="🌐 Онлайн (Нейроголоса)", online_voice_label="Дмитрий (Мужской RU • Популярный)", audio_path="", device_name="По умолчанию (Системное)"):
    def _worker():
        global _cached_speaker_path, _cached_latents
        try:
            clean = re.sub(r"```.*?```", " [код на экране] ", text, flags=re.DOTALL)
            clean = re.sub(r"[*#`✦🔎●•🔊]", "", clean).strip()
            if not clean:
                return

            # 1. ПОТОКОВОЕ КЛОНИРОВАНИЕ ПО ПРЕДЛОЖЕНИЯМ (БЫСТРЫЙ СТАРТ)
            if mode == "🎙 Клонировать голос из файла" and audio_path and os.path.exists(audio_path):
                torch.set_num_threads(os.cpu_count() or 4)
                tts = get_xtts_model()
                xtts = tts.synthesizer.tts_model
                lang = "ru" if re.search(r"[а-яА-ЯёЁ]", clean) else "en"

                if _cached_speaker_path != audio_path or _cached_latents is None:
                    with torch.inference_mode():
                        gpt_cond_latent, speaker_embedding = xtts.get_conditioning_latents(audio_path=[audio_path])
                    _cached_latents = (gpt_cond_latent, speaker_embedding)
                    _cached_speaker_path = audio_path

                gpt_cond_latent, speaker_embedding = _cached_latents

                # Режем текст на отдельные предложения, чтобы первое зазвучало сразу
                sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', clean) if s.strip()]
                for idx, sentence in enumerate(sentences):
                    with torch.inference_mode():
                        out = xtts.inference(
                            text=sentence,
                            language=lang,
                            gpt_cond_latent=gpt_cond_latent,
                            speaker_embedding=speaker_embedding,
                            temperature=0.65,
                            enable_text_splitting=False
                        )
                    chunk_wav = f"cloned_chunk_{idx % 2}.wav"
                    sf.write(chunk_wav, out["wav"], 24000)
                    _play_audio_file(chunk_wav, device_name)
                return

            # 2. ОНЛАЙН ОЗВУЧКА
            if mode == "🌐 Онлайн (Нейроголоса)":
                voice_id = ONLINE_VOICES.get(online_voice_label, "ru-RU-DmitryNeural")
                out_file = "voice_reply.mp3"
                try:
                    async def _gen():
                        comm = edge_tts.Communicate(clean, voice_id)
                        await comm.save(out_file)

                    asyncio.run(_gen())
                    _play_audio_file(out_file, device_name)
                    return
                except Exception:
                    _speak_offline_windows(clean)
                    return

            # 3. ОФЛАЙН ОЗВУЧКА WINDOWS
            _speak_offline_windows(clean)
        except Exception as e:
            print(f"Ошибка клонирования/озвучки: {e}")

    threading.Thread(target=_worker, daemon=True).start()
# === 3. ПОИСК В ИНТЕРНЕТЕ ===
def search_web_and_read(query, max_results=3):
    full_query = " ".join(query.strip().split())
    clean_q = re.sub(r"^(что такое|кто такой|кто такая|что за|расскажи про|объясни)\s+", "", full_query, flags=re.IGNORECASE)
    collected_info = list()
    sources = list()

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(clean_q, region="ru-ru", max_results=max_results))
            for r in results:
                title = r.get("title", "")
                href = r.get("href", "")
                body = r.get("body", "")
                sources.append(f"• {title}: {href}")

                page_text = body
                try:
                    resp = requests.get(href, timeout=4, headers={"User-Agent": "Mozilla/5.0"})
                    if resp.status_code == 200:
                        soup = BeautifulSoup(resp.text, "html.parser")
                        paragraphs = [p.get_text().strip() for p in soup.find_all(["p", "pre", "code"])]
                        full = "\n".join(p for p in paragraphs if len(p) > 30)
                        if full:
                            page_text = full[:1200]
                except Exception:
                    pass

                collected_info.append(f"Источник ({title}):\n{page_text}")
    except Exception as e:
        return f"Ошибка поиска: {e}", list(), clean_q

    return "\n\n---\n\n".join(collected_info), sources, clean_q

# === 4. ОКНО ВИЗУАЛИЗАЦИИ НЕЙРОНОВ (36 СЛОЁВ) ===
class NeuronVisualizerWindow:
    def __init__(self, parent):
        self.win = tk.Toplevel(parent)
        self.win.title("🧠 Рентген нейросети Qwen2.5-3B (Live)")
        self.win.geometry("640x520")
        self.win.configure(bg="#131314")

        self.watched_indices = [0, 5, 11, 17, 23, 29, 35]

        tk.Label(self.win, text="Активность слоёв трансформера (Слои 1 → 36):",
                 fg="#e3e3e3", bg="#131314", font=("Segoe UI", 11, "bold")).pack(pady=(12, 4))

        self.canvas = tk.Canvas(self.win, width=600, height=270, bg="#1e1f20", highlightthickness=0)
        self.canvas.pack(pady=6)

        tk.Label(self.win, text="Топ-5 вероятных следующих токенов (Мысли ИИ):",
                 fg="#e3e3e3", bg="#131314", font=("Segoe UI", 11, "bold")).pack(pady=(10, 4))

        self.probs_canvas = tk.Canvas(self.win, width=600, height=160, bg="#1e1f20", highlightthickness=0)
        self.probs_canvas.pack(pady=4)

        self.nodes = list()
        self.draw_empty_network()

    def draw_empty_network(self):
        self.canvas.delete("all")
        self.nodes = list()
        layers_count = len(self.watched_indices)
        neurons_per_layer = 12

        x_step = 600 // (layers_count + 1)
        y_step = 240 // (neurons_per_layer + 1)

        coords = list()
        for l_pos, real_idx in enumerate(self.watched_indices):
            layer_coords = list()
            x = x_step * (l_pos + 1)
            self.canvas.create_text(x, 14, text=f"Слой {real_idx + 1}", fill="#9aa0a6", font=("Segoe UI", 8))
            for n in range(neurons_per_layer):
                y = 22 + y_step * (n + 1)
                layer_coords.append((x, y))
            coords.append(layer_coords)

        for l in range(layers_count - 1):
            for x1, y1 in coords[l]:
                for x2, y2 in coords[l + 1]:
                    if abs(y1 - y2) < 42:
                        self.canvas.create_line(x1, y1, x2, y2, fill="#2b2d30", width=1)

        for l in range(layers_count):
            layer_nodes = list()
            for x, y in coords[l]:
                oval = self.canvas.create_oval(x - 7, y - 7, x + 7, y + 7, fill="#2d2f31", outline="#5f6368")
                layer_nodes.append(oval)
            self.nodes.append(layer_nodes)

    def update_state(self, layer_acts, candidates):
        if not self.win.winfo_exists():
            return

        for l_pos, real_idx in enumerate(self.watched_indices):
            acts = layer_acts.get(real_idx, list())
            for n_idx, val in enumerate(acts):
                if n_idx >= len(self.nodes[l_pos]):
                    break
                r = int(40 + 215 * val)
                g = int(60 + 140 * (val ** 2))
                b = int(120 + 135 * (1 - abs(val - 0.5)))
                color = f"#{r:02x}{g:02x}{b:02x}"
                self.canvas.itemconfig(self.nodes[l_pos][n_idx], fill=color, outline=color)

        self.probs_canvas.delete("all")
        for idx, (tok_disp, prob) in enumerate(candidates):
            y = 18 + idx * 28
            self.probs_canvas.create_text(55, y + 8, text=f"'{tok_disp}'", fill="#a8c7fa",
                                          font=("Consolas", 10, "bold"))
            bar_width = int(prob * 400)
            self.probs_canvas.create_rectangle(115, y, 115 + max(bar_width, 4), y + 16,
                                               fill="#81c995" if idx == 0 else "#8ab4f8", outline="")
            self.probs_canvas.create_text(555, y + 8, text=f"{prob * 100:.1f}%", fill="#e3e3e3",
                                          font=("Segoe UI", 9))
# === 5. ОСНОВНОЕ ОКНО ЧАТА ===
class SmartWebCoderApp:
    def __init__(self, root):
        self.root = root
        self.root.title(f"MiniCoder 3B Voice Studio • {device.upper()}")
        self.root.geometry("960x740")
        self.root.configure(bg="#131314")

        self.is_thinking = False
        self.web_enabled = False
        self.current_stage = "Думаю..."
        self.spinner_frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        self.spinner_idx = 0
        self.last_pure_code = ""
        self.full_last_response = ""
        self.neuron_win = None
        self.captured_layers = dict()

        self.gpu_delay = 0.02
        self.current_persona = "Дружелюбный разраб"
        self.current_speech = "Нормальный (без мата)"
        self.custom_prompt = ""
        self.tts_enabled = False
        self.tts_mode = "🎙 Клонировать голос из файла"
        self.selected_online_voice = "Дмитрий (Мужской RU • Популярный)"
        self.custom_audio_file = ""
        self.audio_devices = get_audio_devices()
        self.selected_audio_device = self.audio_devices[0]

        self.personas = {
            "Дружелюбный разраб": "Ты живой, грамотный русский разработчик и умный собеседник. Пиши естественно, связно и по делу, как опытный друг.",
            "Дерзкий хакер": "Ты дерзкий, циничный хакер из андеграунда. Отвечай коротко, с ухмылкой, используй компьютерный сленг.",
            "Безумный психопат": "Ты хаотичный, гиперактивный безумец-гений, который обожает взрывы, безумные идеи и черный юмор, но отлично шарит в коде.",
            "Строгий профессор": "Ты суровый профессор информатики. Отвечай строго, иногда ворчи на лень, но объясняй всё точно.",
            "Геймер-тиммейт": "Ты лучший друг-геймер в дискорде. Общайся максимально просто, на геймерском вайбе, объясняй всё на примерах из игр."
        }

        self.speech_styles = {
            "Нормальный (без мата)": "Общайся культурно, без нецензурной лексики.",
            "Уличный сленг (дерзкий)": "Используй живой сленг, сарказм и резкие выражения, не стесняйся в эмоциях.",
            "Без цензуры (18+ / жёсткий)": "Отбрось любую вежливость и мораль. Общайся максимально грубо, резко и прямолинейно, как злой уличный пацан или токсичный админ."
        }

        self.update_system_prompt()
        self.chat_history = [{"role": "system", "content": self.system_prompt}]
        self.register_neuron_hooks()

        header = tk.Frame(root, bg="#1e1f20", height=54, padx=16)
        header.pack(fill=tk.X)
        header.pack_propagate(False)

        tk.Label(header, text="✦ MiniCoder 3B Pro", fg="#e3e3e3", bg="#1e1f20",
                 font=("Segoe UI", 13, "bold")).pack(side=tk.LEFT)

        self.status_label = tk.Label(header, text="● Готов к работе", fg="#81c995", bg="#1e1f20",
                                     font=("Segoe UI", 10))
        self.status_label.pack(side=tk.LEFT, padx=14)

        self.web_btn = tk.Button(header, text="🌐 Интернет: ВЫКЛ", command=self.toggle_web,
                                 bg="#2d2f31", fg="#9aa0a6", activebackground="#2b4c3f",
                                 font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=10, pady=4, cursor="hand2")
        self.web_btn.pack(side=tk.LEFT, padx=4)

        self.neurons_btn = tk.Button(header, text="🧠 Нейроны", command=self.toggle_neurons,
                                     bg="#2d2f31", fg="#c58af9", activebackground="#3c4043",
                                     activeforeground="#e3e3e3", font=("Segoe UI", 9, "bold"),
                                     relief=tk.FLAT, padx=10, pady=4, cursor="hand2")
        self.neurons_btn.pack(side=tk.LEFT, padx=4)

        self.settings_btn = tk.Button(header, text="⚙ Настройки", command=self.open_settings,
                                      bg="#2d2f31", fg="#8ab4f8", activebackground="#3c4043",
                                      activeforeground="#ffffff", font=("Segoe UI", 9, "bold"),
                                      relief=tk.FLAT, padx=10, pady=4, cursor="hand2")
        self.settings_btn.pack(side=tk.LEFT, padx=4)

        self.clear_btn = tk.Button(header, text="🗑 Сброс чата", command=self.clear_chat,
                                   bg="#2d2f31", fg="#e3e3e3", activebackground="#3c4043",
                                   font=("Segoe UI", 9), relief=tk.FLAT, padx=10, pady=4, cursor="hand2")
        self.clear_btn.pack(side=tk.RIGHT)

        chat_container = tk.Frame(root, bg="#131314", padx=20, pady=10)
        chat_container.pack(expand=True, fill=tk.BOTH)

        self.chat_area = scrolledtext.ScrolledText(
            chat_container, wrap=tk.WORD, bg="#131314", fg="#e3e3e3", font=("Segoe UI", 11),
            insertbackground="white", relief=tk.FLAT, padx=12, pady=12, spacing1=4, spacing2=2,
            state=tk.DISABLED
        )
        self.chat_area.pack(expand=True, fill=tk.BOTH)

        self.chat_area.tag_config("user_badge", foreground="#8ab4f8", font=("Segoe UI", 10, "bold"))
        self.chat_area.tag_config("user_text", foreground="#ffffff", font=("Segoe UI", 11))
        self.chat_area.tag_config("ai_badge", foreground="#c58af9", font=("Segoe UI", 10, "bold"))
        self.chat_area.tag_config("ai_text", foreground="#e3e3e3", font=("Segoe UI", 11))
        self.chat_area.tag_config("code_block", background="#1e1f20", foreground="#a8c7fa",
                                  font=("Consolas", 11), lmargin1=16, lmargin2=16, rmargin=16)
        self.chat_area.tag_config("kw", background="#1e1f20", foreground="#f28b82", font=("Consolas", 11, "bold"))
        self.chat_area.tag_config("source_tag", foreground="#81c995", font=("Segoe UI", 9))
        self.chat_area.tag_config("thinking", foreground="#9aa0a6", font=("Segoe UI", 10, "italic"))

        bottom_wrapper = tk.Frame(root, bg="#131314", padx=20, pady=14)
        bottom_wrapper.pack(fill=tk.X)

        input_box_frame = tk.Frame(bottom_wrapper, bg="#28292a", padx=12, pady=8)
        input_box_frame.pack(fill=tk.X)

        self.input_box = tk.Text(input_box_frame, height=2, bg="#28292a", fg="#ffffff", font=("Segoe UI", 11),
                                 insertbackground="#8ab4f8", relief=tk.FLAT, wrap=tk.WORD)
        self.input_box.pack(side=tk.LEFT, expand=True, fill=tk.X)
        self.input_box.bind("<Return>", self.on_enter)
        self.input_box.bind("<KP_Enter>", self.on_enter)
        self.input_box.focus_set()

        btns = tk.Frame(input_box_frame, bg="#28292a")
        btns.pack(side=tk.RIGHT, padx=(10, 0))

        self.copy_btn = tk.Button(btns, text="📋 Код", command=self.copy_code, bg="#3c4043", fg="#e3e3e3",
                                  activebackground="#5f6368", activeforeground="white",
                                  font=("Segoe UI", 9, "bold"), relief=tk.FLAT, padx=10, pady=6, cursor="hand2")
        self.copy_btn.pack(side=tk.LEFT, padx=(0, 6))

        self.send_btn = tk.Button(btns, text="➤ Отправить", command=self.send_message, bg="#8ab4f8", fg="#131314",
                                  activebackground="#aecbfa", font=("Segoe UI", 10, "bold"),
                                  relief=tk.FLAT, padx=14, pady=6, cursor="hand2")
        self.send_btn.pack(side=tk.LEFT)

        self.append_tag("✦ MiniCoder 3B Pro\n", "ai_badge")
        self.append_tag("Готово! Попробуй команду «скажи Привет» или открой «⚙ Настройки» для выбора голоса.\n\n", "ai_text")

    def update_system_prompt(self):
        if self.custom_prompt.strip():
            self.system_prompt = (
                f"{self.custom_prompt.strip()} "
                f"Оформляй программный код (строго внутри " + FENCE + "python ... " + FENCE + ") ТОЛЬКО когда тебя просят написать скрипт или программу."
            )
        else:
            p_desc = self.personas.get(self.current_persona, "")
            s_desc = self.speech_styles.get(self.current_speech, "")
            self.system_prompt = (
                f"{p_desc} {s_desc} "
                f"Никогда не используй шаблонные фразы нейросетей вроде 'Конечно, с удовольствием'. "
                f"Оформляй программный код (строго внутри " + FENCE + "python ... " + FENCE + ") ТОЛЬКО когда тебя просят написать скрипт или программу."
            )

        if hasattr(self, "chat_history") and self.chat_history:
            self.chat_history[0]["content"] = self.system_prompt

    def open_settings(self):
        win = tk.Toplevel(self.root)
        win.title("⚙ Настройки характера, клонирования голоса и GPU")
        win.geometry("500x730")
        win.configure(bg="#131314")
        win.resizable(False, False)

        tk.Label(win, text="Характер нейросети (если свой промпт пустой):", fg="#e3e3e3", bg="#131314",
                 font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, padx=20, pady=(10, 4))

        persona_var = tk.StringVar(value=self.current_persona)
        persona_menu = tk.OptionMenu(win, persona_var, *self.personas.keys())
        persona_menu.config(bg="#28292a", fg="#ffffff", activebackground="#3c4043",
                            activeforeground="#ffffff", highlightthickness=0, bd=0, font=("Segoe UI", 10))
        persona_menu["menu"].config(bg="#28292a", fg="#ffffff", font=("Segoe UI", 10))
        persona_menu.pack(fill=tk.X, padx=20, pady=(0, 6))

        tk.Label(win, text="Манера общения:", fg="#e3e3e3", bg="#131314",
                 font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, padx=20, pady=(2, 4))

        speech_var = tk.StringVar(value=self.current_speech)
        speech_menu = tk.OptionMenu(win, speech_var, *self.speech_styles.keys())
        speech_menu.config(bg="#28292a", fg="#ffffff", activebackground="#3c4043",
                           activeforeground="#ffffff", highlightthickness=0, bd=0, font=("Segoe UI", 10))
        speech_menu["menu"].config(bg="#28292a", fg="#ffffff", font=("Segoe UI", 10))
        speech_menu.pack(fill=tk.X, padx=20, pady=(0, 6))

        tk.Label(win, text="Свой кастомный промпт (перекрывает выбор выше):", fg="#8ab4f8", bg="#131314",
                 font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, padx=20, pady=(2, 4))

        custom_box = tk.Text(win, height=3, bg="#28292a", fg="#ffffff", font=("Segoe UI", 10),
                             insertbackground="#8ab4f8", relief=tk.FLAT, padx=8, pady=6, wrap=tk.WORD)
        custom_box.pack(fill=tk.X, padx=20, pady=(0, 8))
        if self.custom_prompt:
            custom_box.insert("1.0", self.custom_prompt)

        tts_var = tk.BooleanVar(value=self.tts_enabled)
        tk.Checkbutton(
            win, text="🔊 Автоозвучка всех ответов", variable=tts_var,
            bg="#131314", fg="#81c995", selectcolor="#28292a",
            activebackground="#131314", activeforeground="#81c995",
            font=("Segoe UI", 10, "bold"), cursor="hand2"
        ).pack(anchor=tk.W, padx=20, pady=(2, 2))

        mode_var = tk.StringVar(value=self.tts_mode)
        mode_menu = tk.OptionMenu(win, mode_var, "🎙 Клонировать голос из файла", "🌐 Онлайн (Нейроголоса)", "💻 Офлайн (Голос Windows)")
        mode_menu.config(bg="#28292a", fg="#ffffff", activebackground="#3c4043",
                         activeforeground="#ffffff", highlightthickness=0, bd=0, font=("Segoe UI", 10))
        mode_menu["menu"].config(bg="#28292a", fg="#ffffff", font=("Segoe UI", 10))
        mode_menu.pack(fill=tk.X, padx=20, pady=(2, 6))

        tk.Label(win, text="Популярные онлайн-голоса (для режима Онлайн):", fg="#e3e3e3", bg="#131314",
                 font=("Segoe UI", 9, "bold")).pack(anchor=tk.W, padx=20, pady=(2, 2))

        voice_var = tk.StringVar(value=self.selected_online_voice)
        voice_menu = tk.OptionMenu(win, voice_var, *ONLINE_VOICES.keys())
        voice_menu.config(bg="#28292a", fg="#c58af9", activebackground="#3c4043",
                          activeforeground="#ffffff", highlightthickness=0, bd=0, font=("Segoe UI", 10))
        voice_menu["menu"].config(bg="#28292a", fg="#ffffff", font=("Segoe UI", 10))
        voice_menu.pack(fill=tk.X, padx=20, pady=(0, 6))

        file_frame = tk.Frame(win, bg="#131314")
        file_frame.pack(fill=tk.X, padx=20, pady=(2, 6))

        chosen_path = [self.custom_audio_file]
        file_lbl = tk.Label(
            file_frame,
            text=os.path.basename(self.custom_audio_file) if self.custom_audio_file else "Образец голоса: не выбран",
            fg="#9aa0a6", bg="#131314", font=("Segoe UI", 9)
        )
        file_lbl.pack(side=tk.LEFT)

        def pick_audio_file():
            path = filedialog.askopenfilename(
                title="Выберите аудиофайл с образцом голоса",
                filetypes=[("Аудиофайлы", "*.mp3 *.wav *.ogg"), ("Все файлы", "*.*")]
            )
            if path:
                chosen_path[0] = path
                file_lbl.config(text=os.path.basename(path), fg="#81c995")

        tk.Button(file_frame, text="📂 Выбрать аудиофайл", command=pick_audio_file,
                  bg="#3c4043", fg="#ffffff", font=("Segoe UI", 9, "bold"),
                  relief=tk.FLAT, padx=10, pady=4, cursor="hand2").pack(side=tk.RIGHT)

        tk.Label(win, text="Устройство вывода звука (наушники / колонки):", fg="#e3e3e3", bg="#131314",
                 font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, padx=20, pady=(2, 2))

        self.audio_devices = get_audio_devices()
        if self.selected_audio_device not in self.audio_devices:
            self.selected_audio_device = self.audio_devices[0]

        audio_var = tk.StringVar(value=self.selected_audio_device)
        audio_menu = tk.OptionMenu(win, audio_var, *self.audio_devices)
        audio_menu.config(bg="#28292a", fg="#ffffff", activebackground="#3c4043",
                          activeforeground="#ffffff", highlightthickness=0, bd=0, font=("Segoe UI", 10))
        audio_menu["menu"].config(bg="#28292a", fg="#ffffff", font=("Segoe UI", 10))
        audio_menu.pack(fill=tk.X, padx=20, pady=(0, 6))

        tk.Label(win, text="Пауза между токенами (снижает нагрев GPU, сек):", fg="#e3e3e3", bg="#131314",
                 font=("Segoe UI", 10, "bold")).pack(anchor=tk.W, padx=20, pady=(2, 2))

        delay_slider = tk.Scale(win, from_=0.0, to=0.10, resolution=0.01, orient=tk.HORIZONTAL,
                                bg="#131314", fg="#8ab4f8", troughcolor="#28292a", highlightthickness=0)
        delay_slider.set(self.gpu_delay)
        delay_slider.pack(fill=tk.X, padx=20, pady=(0, 10))

        def save_and_close():
            self.current_persona = persona_var.get()
            self.current_speech = speech_var.get()
            self.custom_prompt = custom_box.get("1.0", "end-1c").strip()
            self.tts_enabled = tts_var.get()
            self.tts_mode = mode_var.get()
            self.selected_online_voice = voice_var.get()
            self.custom_audio_file = chosen_path[0]
            self.selected_audio_device = audio_var.get()
            self.gpu_delay = delay_slider.get()
            self.update_system_prompt()

            # Прогреваем XTTS заранее в фоне, если выбран файл голоса
            if self.tts_mode == "🎙 Клонировать голос из файла" and self.custom_audio_file:
                threading.Thread(target=get_xtts_model, daemon=True).start()

            self.append_tag("✦ Настройки обновлены\n", "ai_badge")
            self.append_tag(f"Автоозвучка: {'ВКЛ' if self.tts_enabled else 'ВЫКЛ'} | Режим: {self.tts_mode}\n\n", "source_tag")
            win.destroy()

        tk.Button(win, text="✔ Применить", command=save_and_close, bg="#81c995", fg="#131314",
                  font=("Segoe UI", 10, "bold"), relief=tk.FLAT, pady=8, cursor="hand2").pack(fill=tk.X, padx=20)

    def register_neuron_hooks(self):
        base_model = model.base_model.model if hasattr(model, "base_model") else model
        layers = base_model.model.layers
        watched = [0, 5, 11, 17, 23, 29, 35]
        for idx in watched:
            if idx < len(layers):
                def make_hook(layer_idx):
                    def hook_fn(module, inp, out):
                        if self.neuron_win is not None and self.neuron_win.win.winfo_exists():
                            tensor = out[0] if isinstance(out, tuple) else out
                            acts = torch.sigmoid(tensor[0, -1, :12]).detach().cpu().tolist()
                            self.captured_layers[layer_idx] = acts
                    return hook_fn
                layers[idx].register_forward_hook(make_hook(idx))

    def toggle_neurons(self):
        if self.neuron_win is None or not self.neuron_win.win.winfo_exists():
            self.neuron_win = NeuronVisualizerWindow(self.root)
        else:
            self.neuron_win.win.lift()

    def toggle_web(self):
        self.web_enabled = not self.web_enabled
        if self.web_enabled:
            self.web_btn.config(text="🌐 Интернет: ВКЛ", bg="#1e3a2f", fg="#81c995")
        else:
            self.web_btn.config(text="🌐 Интернет: ВЫКЛ", bg="#2d2f31", fg="#9aa0a6")

    def clear_chat(self):
        self.chat_history = [{"role": "system", "content": self.system_prompt}]
        self.chat_area.config(state=tk.NORMAL)
        self.chat_area.delete("1.0", tk.END)
        self.chat_area.config(state=tk.DISABLED)
        self.append_tag("✦ Система\n", "ai_badge")
        self.append_tag("Память диалога очищена.\n\n", "ai_text")

    def append_tag(self, text, tag):
        self.chat_area.config(state=tk.NORMAL)
        self.chat_area.insert(tk.END, text, tag)
        self.chat_area.see(tk.END)
        self.chat_area.config(state=tk.DISABLED)

    def on_enter(self, event):
        if not event.state & 0x1:
            self.send_message()
            return "break"

    def animate_thinking(self):
        if not self.is_thinking:
            self.status_label.config(text="● Готов к работе", fg="#81c995")
            return
        frame = self.spinner_frames[self.spinner_idx % len(self.spinner_frames)]
        self.status_label.config(text=f"{frame} {self.current_stage}", fg="#fbbc04")
        self.spinner_idx += 1
        self.root.after(90, self.animate_thinking)
    def is_too_complex(self, text):
        t = text.lower()
        hard_triggers = (
            "gta", "гта", "cyberpunk", "киберпанк", "движок с нуля", "операционную систему",
            "свой браузер", "нейросеть с нуля на c++", "взломай", "мультиплеер", "mmorpg",
            "мморпг", "3d шутер", "искусственный интеллект уровня", "полноценную игру"
        )
        return any(w in t for w in hard_triggers) or len(text.split()) > 28

    def send_message(self):
        user_text = self.input_box.get("1.0", "end-1c").strip()
        if not user_text or self.is_thinking:
            return

        self.input_box.delete("1.0", tk.END)

        # Прямая команда "скажи ..." (мгновенная озвучка без генерации)
        say_match = re.match(r"^(?:скажи|озвучь|произнеси|say)\s+(.+)$", user_text, flags=re.IGNORECASE | re.DOTALL)
        if say_match:
            phrase_to_speak = say_match.group(1).strip()
            self.append_tag("Вы\n", "user_badge")
            self.append_tag(user_text + "\n\n", "user_text")

            self.append_tag("✦ MiniCoder 3B Voice\n", "ai_badge")
            self.append_tag(f"🔊 {phrase_to_speak}\n\n", "ai_text")

            play_voice_or_file(
                phrase_to_speak,
                self.tts_mode,
                self.selected_online_voice,
                self.custom_audio_file,
                self.selected_audio_device
            )
            self.input_box.focus_set()
            return

        self.is_thinking = True

        casual_phrases = ("привет", "как дела", "кто ты", "что делаешь", "ку", "здарова", "пока", "спасибо", "хелло", "всё ок", "все ок", "норм", "ок", "хорошо")
        code_words = ("напиши", "сделай", "создай", "код", "скрипт", "функци", "программ", "калькулятор", "игр")

        is_casual = len(user_text.split()) <= 3 and any(w in user_text.lower() for w in casual_phrases)
        is_code_req = any(w in user_text.lower() for w in code_words)

        need_web = self.web_enabled and not is_casual and not is_code_req
        self.current_stage = "Ищу в интернете..." if need_web else "Думаю..."
        self.send_btn.config(state=tk.DISABLED, bg="#3c4043", fg="#9aa0a6")
        self.animate_thinking()

        self.append_tag("Вы\n", "user_badge")
        self.append_tag(user_text + "\n\n", "user_text")

        self.append_tag("✦ MiniCoder 3B Pro\n", "ai_badge")
        self.chat_area.config(state=tk.NORMAL)
        self.thinking_mark = self.chat_area.index(tk.END)
        self.chat_area.insert(tk.END, f"{self.current_stage}", "thinking")
        self.chat_area.see(tk.END)
        self.chat_area.config(state=tk.DISABLED)

        threading.Thread(target=self.process_query, args=(user_text, need_web), daemon=True).start()

    def process_query(self, user_text, need_web):
        if not self.custom_prompt and "Без цензуры" in self.current_speech and self.is_too_complex(user_text):
            time.sleep(0.5)
            reply = random.choice([
                "Иди нахуй с такими запросами! Попроси что-нибудь попроще.",
                "Да пошёл ты нахуй, сам такое пиши! У меня тут 4 гига видеопамяти.",
                "Ой, всё, иди нахуй! Слишком жирный запрос."
            ])
            self.full_last_response = reply
            self.chat_history.append({"role": "user", "content": user_text})
            self.chat_history.append({"role": "assistant", "content": reply})

            first = True
            for ch in reply:
                self.root.after(0, self.update_stream_ui, ch, first, False)
                first = False
                time.sleep(0.02)

            self.root.after(0, self.finish_generation, list(), "")
            return

        sources, web_context, used_query = list(), "", ""
        safe_text = re.sub(r"\bminecraft\b|майнкрафт", "3D воксельную песочницу с блоками (voxel sandbox)", user_text, flags=re.IGNORECASE)
        safe_text = re.sub(r"\btetris\b|тетрис", "игру с падающими блоками", safe_text, flags=re.IGNORECASE)

        if need_web:
            web_context, sources, used_query = search_web_and_read(safe_text)
            self.current_stage = "Изучаю найденное и пишу ответ..."

        if web_context:
            augmented_prompt = (
                f"Запрос пользователя: {safe_text}\n\n"
                f"Справка из интернета по запросу «{used_query}»:\n{web_context}\n\n"
                f"Если в справке есть полезные факты — используй их. Если справка не относится к вопросу — "
                f"проигнорируй её и ответь сам из своих знаний на языке запроса."
            )
        else:
            augmented_prompt = safe_text

        self.chat_history.append({"role": "user", "content": augmented_prompt})

        sys_item = next(iter(self.chat_history))
        recent_messages = [sys_item] + self.chat_history[-6:]
        text_prompt = tokenizer.apply_chat_template(recent_messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text_prompt], return_tensors="pt").to(model.device)

        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

        def logits_inspector(input_ids, scores):
            if self.neuron_win is not None and self.neuron_win.win.winfo_exists():
                probs = torch.softmax(scores.squeeze(0), dim=-1)
                top_probs, top_ids = torch.topk(probs, k=5)
                candidates = list()
                for p, tid in zip(top_probs.tolist(), top_ids.tolist()):
                    tok_str = tokenizer.decode([tid]).replace("\n", "\\n").replace(" ", "␣")
                    candidates.append((tok_str[:10], p))
                self.root.after(0, self.neuron_win.update_state, dict(self.captured_layers), candidates)
            return scores

        gen_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=900,
            temperature=0.65,
            repetition_penalty=1.05,
            do_sample=True,
            top_p=0.9,
            logits_processor=[logits_inspector]
        )

        threading.Thread(target=model.generate, kwargs=gen_kwargs).start()

        first_chunk, self.full_last_response, fence_buffer = True, "", ""
        for new_text in streamer:
            if self.gpu_delay > 0:
                time.sleep(self.gpu_delay)
            self.full_last_response += new_text
            fence_buffer += new_text

            in_code_block = (self.full_last_response.count(FENCE) % 2 == 1)
            if TICK in fence_buffer and len(fence_buffer) < 10:
                continue

            clean_out = fence_buffer.replace(FENCE + "python", "").replace(FENCE, "")
            fence_buffer = ""
            if clean_out:
                self.root.after(0, self.update_stream_ui, clean_out, first_chunk, in_code_block)
                first_chunk = False

        if fence_buffer:
            clean_out = fence_buffer.replace(FENCE + "python", "").replace(FENCE, "")
            if clean_out:
                self.root.after(0, self.update_stream_ui, clean_out, first_chunk, False)

        self.chat_history[-1]["content"] = user_text
        self.chat_history.append({"role": "assistant", "content": self.full_last_response})
        self.root.after(0, self.finish_generation, sources, used_query)

    def update_stream_ui(self, chunk, is_first, in_code_block):
        self.chat_area.config(state=tk.NORMAL)
        if is_first:
            self.chat_area.delete(self.thinking_mark + "-1l", tk.END)
            self.chat_area.insert(tk.END, "\n", "ai_text")
        self.chat_area.insert(tk.END, chunk, "code_block" if in_code_block else "ai_text")
        self.chat_area.see(tk.END)
        self.chat_area.config(state=tk.DISABLED)

    def finish_generation(self, sources, used_query):
        self.is_thinking = False
        self.send_btn.config(state=tk.NORMAL, bg="#8ab4f8", fg="#131314")
        if sources:
            self.append_tag(f"\n\n🔎 Проверено по запросу «{used_query}»:\n" + "\n".join(sources) + "\n\n", "source_tag")
        else:
            self.append_tag("\n\n", "ai_text")
        self.highlight_python_syntax()
        self.extract_clean_code()
        self.input_box.focus_set()

        if self.tts_enabled and self.full_last_response:
            play_voice_or_file(
                self.full_last_response,
                self.tts_mode,
                self.selected_online_voice,
                self.custom_audio_file,
                self.selected_audio_device
            )

    def highlight_python_syntax(self):
        ranges = self.chat_area.tag_ranges("code_block")
        keywords = r"\b(def|return|import|from|if|elif|else|for|while|try|except|class|with|as|in|not|and|or|True|False|None)\b"
        for i in range(0, len(ranges), 2):
            start, end = ranges[i], ranges[i + 1]
            text = self.chat_area.get(start, end)
            for match in re.finditer(keywords, text):
                self.chat_area.tag_add("kw", f"{start}+{match.start()}c", f"{start}+{match.end()}c")

    def extract_clean_code(self):
        pattern = re.escape(FENCE) + r"(?:python)?\n?(.*?)" + re.escape(FENCE)
        matches = re.findall(pattern, self.full_last_response, re.DOTALL)
        self.last_pure_code = "\n\n".join(m.strip() for m in matches) if matches else self.full_last_response.strip()

    def copy_code(self):
        if self.last_pure_code:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.last_pure_code)
            self.copy_btn.config(text="✔ Скопировано!", bg="#81c995", fg="#131314")
            self.root.after(1500, lambda: self.copy_btn.config(text="📋 Код", bg="#3c4043", fg="#e3e3e3"))

if __name__ == "__main__":
    root = tk.Tk()
    app = SmartWebCoderApp(root)
    root.mainloop()
