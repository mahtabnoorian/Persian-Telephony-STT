# -*- coding: utf-8 -*-
import os
import json
import datetime
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import sounddevice as sd
import soundfile as sf
import numpy as np
import requests
import threading

SAMPLE_RATE = 8000
CHANNELS = 2
OUTPUT_DIR = "dataset_calls"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ✅ گام ۱: آدرس دقیق سرور (همان آی‌پی که در test_stt.py کار می‌کرد)
STT_SERVER_URL = "http://192.168.11.142:8001/listen"

# 🎨 رنگ‌بندی تم آبی/سفید
BG_COLOR = "#F4F7F6"          
CARD_BG = "#FFFFFF"           
PRIMARY_BLUE = "#007BFF"      
PRIMARY_HOVER = "#0056b3"     
TEXT_DARK = "#202124"         
TEXT_MUTED = "#5F6368"        
BORDER_COLOR = "#E0E0E0"      

def add_noise_floor(audio, level_db=-60.0):
    noise = np.random.randn(len(audio)).astype(np.float32)
    noise *= 10 ** (level_db / 20)
    return (audio + noise).astype(np.float32)

DIALOGS = [
    {"id": 1, "agent": "سلام روز بخیر، پشتیبانی همراه اول، چطور می‌تونم کمکتون کنم؟", "customer": "سلام، اینترنت گوشیم از صبح قطع شده، بسته‌ام تموم نشده."},
    {"id": 2, "agent": "شماره خطتون رو بفرمایید تا وضعیت خط رو بررسی کنم.", "customer": "صفر نهصد و دوازده، دویست و سی و چهار، پنجاه و شش هفتاد و هشت."},
    {"id": 3, "agent": "بله، سیستم نشون میده که در منطقه شما دکل در حال بروزرسانی هست.", "customer": "تا کی این مشکل رفع میشه؟ من کار ضروری دارم."},
]

class RecorderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("داشبورد هوشمند مکالمه")
        self.root.geometry("900x750")
        self.root.configure(bg=BG_COLOR)

        self.index = 0
        self.turn = "agent"
        self.recording_data = {}
        self.current_recording = []
        self.is_recording = False
        self.stream = None
        self.agent_audio = None
        self.customer_audio = None

        self.build_ui()
        self.update_ui()

    def build_ui(self):
        # ─── هدر بالای صفحه ───
        header = tk.Frame(self.root, bg=BG_COLOR, pady=20)
        header.pack(fill=tk.X)
        tk.Label(header, text="🤖 دستیار هوشمند مرکز تماس", font=("Segoe UI", 18, "bold"), bg=BG_COLOR, fg=TEXT_DARK).pack()

        # ─── انتخاب دستگاه صدا ───
        device_frame = tk.Frame(self.root, bg=BG_COLOR)
        device_frame.pack(pady=(0, 10))
        tk.Label(device_frame, text="میکروفون:", font=("Segoe UI", 10), bg=BG_COLOR, fg=TEXT_MUTED).pack(side=tk.RIGHT, padx=5)

        self.device_var = tk.StringVar()
        self.device_combo = ttk.Combobox(device_frame, textvariable=self.device_var, state="readonly", width=40, font=("Segoe UI", 10))
        try:
            devices = sd.query_devices()
            input_devices = [(i, d['name']) for i, d in enumerate(devices) if d['max_input_channels'] > 0]
            self.device_combo['values'] = [f"{i}: {name}" for i, name in input_devices]
            if input_devices: self.device_combo.current(0)
        except Exception:
            self.device_combo['values'] = ["0: (default)"]
            self.device_combo.current(0)
        self.device_combo.pack(side=tk.RIGHT)

        # ─── کارت نمایش متن راهنما ───
        prompt_card = tk.Frame(self.root, bg=CARD_BG, highlightbackground=BORDER_COLOR, highlightthickness=1)
        prompt_card.pack(padx=40, pady=15, fill=tk.X)

        self.lbl_progress = tk.Label(prompt_card, text="", font=("Segoe UI", 10, "bold"), bg=CARD_BG, fg=PRIMARY_BLUE)
        self.lbl_progress.pack(pady=(15, 5))
        self.lbl_speaker = tk.Label(prompt_card, text="", font=("Segoe UI", 12, "bold"), bg=CARD_BG, fg=TEXT_DARK)
        self.lbl_speaker.pack()
        
        self.lbl_prompt = tk.Label(prompt_card, text="", font=("Segoe UI", 14), bg=CARD_BG, fg=TEXT_DARK, wraplength=800, justify="center")
        self.lbl_prompt.pack(pady=20, padx=20)

        # ─── دکمه‌های کنترل ───
        btn_frame = tk.Frame(self.root, bg=BG_COLOR)
        btn_frame.pack(pady=10)

        self.btn_action = tk.Button(btn_frame, text="🎙️ شروع ضبط", font=("Segoe UI", 12, "bold"), 
                                    bg=PRIMARY_BLUE, fg="white", activebackground=PRIMARY_HOVER, activeforeground="white",
                                    relief="flat", padx=30, pady=10, cursor="hand2", command=self.toggle_record)
        self.btn_action.pack(side=tk.RIGHT, padx=10)

        self.btn_redo = tk.Button(btn_frame, text="↺ تلاش مجدد", font=("Segoe UI", 11), 
                                  bg="#E0E0E0", fg=TEXT_DARK, relief="flat", padx=15, pady=10, cursor="hand2", command=self.redo_dialog)
        self.btn_redo.pack(side=tk.RIGHT, padx=10)

        self.btn_next = tk.Button(btn_frame, text="مرحله بعد ⬅", font=("Segoe UI", 11), 
                                  bg="#28a745", fg="white", relief="flat", padx=15, pady=10, cursor="hand2", 
                                  command=self.next_dialog, state=tk.DISABLED)
        self.btn_next.pack(side=tk.LEFT, padx=10)

        self.lbl_status = tk.Label(self.root, text="آماده به کار", font=("Segoe UI", 10), bg=BG_COLOR, fg=TEXT_MUTED)
        self.lbl_status.pack(pady=5)

        # ─── بخش نمایش خروجی‌ها (STT و LLM) ───
        results_frame = tk.Frame(self.root, bg=BG_COLOR)
        results_frame.pack(padx=40, pady=10, fill=tk.BOTH, expand=True)

        # کارت STT (سمت راست)
        stt_frame = tk.Frame(results_frame, bg=CARD_BG, highlightbackground=BORDER_COLOR, highlightthickness=1)
        stt_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(0, 10))
        tk.Label(stt_frame, text="📝 متن استخراج‌شده (STT)", font=("Segoe UI", 11, "bold"), bg=CARD_BG, fg=TEXT_DARK).pack(anchor=tk.E, padx=15, pady=10)
        self.txt_stt = scrolledtext.ScrolledText(stt_frame, height=8, font=("Segoe UI", 11), bg=CARD_BG, fg=TEXT_DARK, relief="flat", wrap=tk.WORD, padx=10, pady=10)
        self.txt_stt.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        self.txt_stt.config(state=tk.DISABLED)

        # کارت LLM (سمت چپ)
        llm_frame = tk.Frame(results_frame, bg=CARD_BG, highlightbackground=BORDER_COLOR, highlightthickness=1)
        llm_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(10, 0))
        tk.Label(llm_frame, text="🤖 پاسخ هوش مصنوعی (LLM)", font=("Segoe UI", 11, "bold"), bg=CARD_BG, fg=TEXT_DARK).pack(anchor=tk.E, padx=15, pady=10)
        self.txt_llm = scrolledtext.ScrolledText(llm_frame, height=8, font=("Segoe UI", 11), bg=CARD_BG, fg=TEXT_DARK, relief="flat", wrap=tk.WORD, padx=10, pady=10)
        self.txt_llm.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        self.txt_llm.config(state=tk.DISABLED)

    def _selected_device_index(self):
        val = self.device_var.get()
        if not val: return None
        try: return int(val.split(":")[0])
        except Exception: return None

    def update_ui(self):
        item = DIALOGS[self.index]
        self.lbl_progress.config(text=f"مکالمه {self.index + 1} از {len(DIALOGS)}")

        if self.turn == "agent":
            self.lbl_speaker.config(text="نوبت: کارشناس / اپراتور (کانال چپ)", fg=PRIMARY_BLUE)
            self.lbl_prompt.config(text=f"« {item['agent']} »")
        else:
            self.lbl_speaker.config(text="نوبت: مشتری (کانال راست)", fg="#d9534f")
            self.lbl_prompt.config(text=f"« {item['customer']} »")

        self.btn_action.config(text="🎙️ شروع ضبط", bg=PRIMARY_BLUE, state=tk.NORMAL)
        self.btn_next.config(state=tk.DISABLED)
        self.lbl_status.config(text="روی دکمه شروع ضبط کلیک کنید و متن بالا را بخوانید", fg=TEXT_MUTED)
        
        self.set_text(self.txt_stt, "")
        self.set_text(self.txt_llm, "")

    def toggle_record(self):
        if not self.is_recording:
            self.is_recording = True
            self.current_recording = []
            self.btn_action.config(text="⏹️ توقف ضبط", bg="#DC3545")
            self.lbl_status.config(text="در حال ضبط صدا...", fg="#DC3545")

            device_idx = self._selected_device_index()
            def callback(indata, frames, time_info, status):
                if self.is_recording:
                    self.current_recording.append(indata.copy())

            try:
                self.stream = sd.InputStream(device=device_idx, samplerate=SAMPLE_RATE, channels=1, dtype='float32', callback=callback)
                self.stream.start()
            except Exception as e:
                self.is_recording = False
                self.btn_action.config(text="🎙️ شروع ضبط", bg=PRIMARY_BLUE)
                messagebox.showerror("خطا", f"امکان شروع ضبط نیست:\n{e}")
        else:
            self.is_recording = False
            try:
                self.stream.stop()
                self.stream.close()
            except: pass
            self.stream = None

            if not self.current_recording:
                self.lbl_status.config(text="⚠️ هیچ صدایی ضبط نشد", fg="red")
                self.btn_action.config(text="🎙️ شروع ضبط", bg=PRIMARY_BLUE)
                return

            audio = np.concatenate(self.current_recording, axis=0).flatten().astype(np.float32)
            if len(audio) < SAMPLE_RATE * 0.3:
                self.lbl_status.config(text="⚠️ صدا خیلی کوتاه است.", fg="red")
                self.btn_action.config(text="🎙️ شروع ضبط", bg=PRIMARY_BLUE)
                return

            if self.turn == "agent":
                self.agent_audio = audio
                self.turn = "customer"
                self.update_ui()
            else:
                self.customer_audio = audio
                self.process_and_save()

    def process_and_save(self):
        # ذخیره فایل استریو
        silence_c = add_noise_floor(np.zeros(len(self.agent_audio), dtype=np.float32))
        silence_a = add_noise_floor(np.zeros(len(self.customer_audio), dtype=np.float32))
        
        ch_left = np.concatenate([self.agent_audio, silence_a])
        ch_right = np.concatenate([silence_c, self.customer_audio])
        stereo_audio = np.stack([ch_left, ch_right], axis=1)

        fname = f"call_{self.index + 1:02d}_8k.wav"
        fpath = os.path.join(OUTPUT_DIR, fname)
        sf.write(fpath, stereo_audio, SAMPLE_RATE, subtype='PCM_16')

        d = DIALOGS[self.index]
        self.recording_data[fname] = {
            "file": fname,
            "agent_transcript": d["agent"],
            "customer_transcript": d["customer"],
            "recorded_at": datetime.datetime.now().isoformat()
        }
        self._save_gt()

        self.lbl_status.config(text="⏳ در حال ارسال به سرور و پردازش هوش مصنوعی...", fg=PRIMARY_BLUE)
        self.btn_action.config(state=tk.DISABLED)
        self.btn_redo.config(state=tk.DISABLED)
        
        self.set_text(self.txt_stt, "در حال تبدیل صدا به متن...")
        self.set_text(self.txt_llm, "منتظر پاسخ از سرور LLM...")

        thread = threading.Thread(target=self.send_to_server, args=(fpath, fname))
        thread.daemon = True
        thread.start()

    # ✅ گام ۲: تابع اصلاح‌شده با مدیریت خطای دقیق
    def send_to_server(self, filepath, filename):
        try:
            with open(filepath, 'rb') as f:
                files = {'file': (filename, f, 'audio/wav')}
                data = {'session_id': filename}
                response = requests.post(STT_SERVER_URL, files=files, data=data, timeout=120)
            
            if response.status_code == 200:
                try:
                    result = response.json()
                    stt_text = result.get("stt_text", "(متنی تشخیص داده نشد)")
                    llm_answer = result.get("llm_answer", "(پاسخی دریافت نشد)")
                    
                    self.root.after(0, lambda: self.set_text(self.txt_stt, stt_text))
                    self.root.after(0, lambda: self.set_text(self.txt_llm, llm_answer))
                    self.root.after(0, lambda: self.lbl_status.config(text="✅ پردازش با موفقیت انجام شد.", fg="#28a745"))
                    self.root.after(0, lambda: self.btn_next.config(state=tk.NORMAL))
                except json.JSONDecodeError:
                    self.root.after(0, lambda: self.set_text(self.txt_stt, f"❌ سرور پاسخ خالی یا نامعتبر داد.\nپاسخ دریافتی: {response.text}"))
                    self.root.after(0, lambda: self.lbl_status.config(text="❌ خطا در پردازش", fg="red"))
            else:
                err_msg = response.text
                if "application/json" in response.headers.get("content-type", ""):
                    try:
                        err_msg = response.json().get("detail", response.text)
                    except: pass
                
                self.root.after(0, lambda: self.set_text(self.txt_stt, f"❌ خطای سرور (کد {response.status_code}):\n{err_msg}"))
                self.root.after(0, lambda: self.lbl_status.config(text="❌ خطا در پردازش", fg="red"))
        
        except requests.exceptions.ConnectionError:
            self.root.after(0, lambda: self.set_text(self.txt_stt, f"❌ خطای اتصال: سرور روی آدرس {STT_SERVER_URL} خاموش است یا آی‌پی اشتباه است."))
            self.root.after(0, lambda: self.lbl_status.config(text="❌ خطای ارتباط", fg="red"))
        except Exception as e:
            self.root.after(0, lambda: self.set_text(self.txt_stt, f"❌ خطای شبکه: {str(e)}"))
            self.root.after(0, lambda: self.lbl_status.config(text="❌ خطای ارتباط با سرور", fg="red"))
        finally:
            self.root.after(0, lambda: self.btn_action.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.btn_redo.config(state=tk.NORMAL))

    def set_text(self, widget, text):
        widget.config(state=tk.NORMAL)
        widget.delete(1.0, tk.END)
        widget.insert(tk.END, text)
        widget.config(state=tk.DISABLED)

    def next_dialog(self):
        self.index += 1
        self.turn = "agent"
        self.agent_audio = None
        self.customer_audio = None

        if self.index < len(DIALOGS):
            self.update_ui()
        else:
            self.finish_all()

    def redo_dialog(self):
        if messagebox.askyesno("تلاش مجدد", "آیا مطمئنی می‌خواهی این مکالمه از اول ضبط شود؟"):
            self.agent_audio = None
            self.customer_audio = None
            self.turn = "agent"
            self.update_ui()

    def _save_gt(self):
        gt_path = os.path.join(OUTPUT_DIR, "ground_truth.json")
        merged = {}
        if os.path.exists(gt_path):
            try:
                with open(gt_path, "r", encoding="utf-8") as f: merged = json.load(f)
            except: pass
        merged.update(self.recording_data)
        with open(gt_path, "w", encoding="utf-8") as f:
            json.dump(merged, f, ensure_ascii=False, indent=2)

    def finish_all(self):
        self.btn_action.config(state=tk.DISABLED)
        self.btn_next.config(state=tk.DISABLED)
        self.btn_redo.config(state=tk.DISABLED)
        messagebox.showinfo("اتمام کار", "تمام مکالمات ضبط و پردازش شدند. فایل‌ها در پوشه dataset_calls ذخیره شده‌اند.")
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = RecorderApp(root)
    root.mainloop()