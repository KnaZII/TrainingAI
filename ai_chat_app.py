#!/usr/bin/env python3
"""
Современное GUI приложение для чата с дообученной AI моделью
Поддерживает подсветку синтаксиса, копирование кода, темную тему
"""

import os
import sys
import json
import torch
import threading
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
from pathlib import Path
import re
from datetime import datetime

# Настройка DirectML для AMD GPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""
try:
    import torch_directml
    use_directml = torch_directml.is_available()
except ImportError:
    use_directml = False

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

import warnings
warnings.filterwarnings("ignore")


class CodeHighlighter:
    """Класс для подсветки синтаксиса кода"""
    
    def __init__(self, text_widget):
        self.text_widget = text_widget
        self.setup_tags()
    
    def setup_tags(self):
        """Настройка тегов для подсветки"""
        # Python keywords
        self.text_widget.tag_configure("keyword", foreground="#ff7b72", font=("Consolas", 10, "bold"))
        # Strings
        self.text_widget.tag_configure("string", foreground="#a5d6ff")
        # Comments
        self.text_widget.tag_configure("comment", foreground="#8b949e", font=("Consolas", 10, "italic"))
        # Functions
        self.text_widget.tag_configure("function", foreground="#d2a8ff")
        # Numbers
        self.text_widget.tag_configure("number", foreground="#79c0ff")
        # Code blocks
        self.text_widget.tag_configure("code_block", background="#161b22", foreground="#e6edf3", 
                                     font=("Consolas", 10), relief="solid", borderwidth=1)
    
    def highlight_code(self, start_index, end_index):
        """Подсветка кода в указанном диапазоне"""
        content = self.text_widget.get(start_index, end_index)
        
        # Python keywords
        keywords = r'\b(def|class|if|else|elif|for|while|try|except|import|from|return|yield|with|as|lambda|and|or|not|in|is|None|True|False)\b'
        for match in re.finditer(keywords, content):
            start = f"{start_index.split('.')[0]}.{int(start_index.split('.')[1]) + match.start()}"
            end = f"{start_index.split('.')[0]}.{int(start_index.split('.')[1]) + match.end()}"
            self.text_widget.tag_add("keyword", start, end)
        
        # Strings
        strings = r'["\']([^"\'\\]|\\.)*["\']'
        for match in re.finditer(strings, content):
            start = f"{start_index.split('.')[0]}.{int(start_index.split('.')[1]) + match.start()}"
            end = f"{start_index.split('.')[0]}.{int(start_index.split('.')[1]) + match.end()}"
            self.text_widget.tag_add("string", start, end)
        
        # Comments
        comments = r'#.*$'
        for match in re.finditer(comments, content, re.MULTILINE):
            start = f"{start_index.split('.')[0]}.{int(start_index.split('.')[1]) + match.start()}"
            end = f"{start_index.split('.')[0]}.{int(start_index.split('.')[1]) + match.end()}"
            self.text_widget.tag_add("comment", start, end)
        
        # Numbers
        numbers = r'\b\d+\.?\d*\b'
        for match in re.finditer(numbers, content):
            start = f"{start_index.split('.')[0]}.{int(start_index.split('.')[1]) + match.start()}"
            end = f"{start_index.split('.')[0]}.{int(start_index.split('.')[1]) + match.end()}"
            self.text_widget.tag_add("number", start, end)


class AIModel:
    """Класс для работы с AI моделью"""
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = None
        self.is_loaded = False
    
    def find_latest_model(self):
        """Поиск последней обученной модели"""
        output_dir = Path("outputs")
        if not output_dir.exists():
            return None
        
        directml_folders = list(output_dir.glob("directml_*"))
        if not directml_folders:
            return None
        
        latest_folder = max(directml_folders, key=lambda x: x.stat().st_mtime)
        return latest_folder / "final_model"
    
    def load_model(self, progress_callback=None):
        """Загрузка модели"""
        try:
            if progress_callback:
                progress_callback("Поиск модели...")
            
            model_path = self.find_latest_model()
            if not model_path or not model_path.exists():
                raise Exception("Обученная модель не найдена!")
            
            if progress_callback:
                progress_callback(f"Найдена модель: {model_path.parent.name}")
            
            # Определяем устройство
            if use_directml and torch_directml.is_available():
                self.device = torch_directml.device()
                device_name = "DirectML (AMD GPU)"
            else:
                self.device = torch.device("cpu")
                device_name = "CPU"
            
            if progress_callback:
                progress_callback(f"Используем: {device_name}")
            
            # Загружаем токенизатор
            if progress_callback:
                progress_callback("Загрузка токенизатора...")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(model_path),
                trust_remote_code=True
            )
            
            # Загружаем базовую модель
            if progress_callback:
                progress_callback("Загрузка базовой модели...")
            
            base_model = AutoModelForCausalLM.from_pretrained(
                "deepseek-coder-1.3b-instruct",
                torch_dtype=torch.float32 if use_directml else torch.float16,
                trust_remote_code=True,
                low_cpu_mem_usage=True
            )
            
            # Загружаем LoRA адаптер
            if progress_callback:
                progress_callback("Загрузка дообученной модели...")
            
            self.model = PeftModel.from_pretrained(base_model, str(model_path))
            self.model = self.model.to(self.device)
            self.model.eval()
            
            self.is_loaded = True
            
            if progress_callback:
                progress_callback("✅ Модель загружена успешно!")
            
            return True
            
        except Exception as e:
            if progress_callback:
                progress_callback(f"❌ Ошибка: {str(e)}")
            return False
    
    def generate_response(self, prompt, max_length=512, temperature=0.7):
        """Генерация ответа модели"""
        if not self.is_loaded:
            return "❌ Модель не загружена!"
        
        try:
            # Форматируем промпт
            formatted_prompt = f"### Instruction:\n{prompt}\n\n### Response:\n"
            
            # Токенизируем
            inputs = self.tokenizer(
                formatted_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=max_length//2
            ).to(self.device)
            
            # Генерируем
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    temperature=temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                    no_repeat_ngram_size=2
                )
            
            # Декодируем
            full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Извлекаем ответ
            if "### Response:\n" in full_response:
                response = full_response.split("### Response:\n")[1].strip()
            else:
                response = full_response.strip()
            
            return response
            
        except Exception as e:
            return f"❌ Ошибка генерации: {str(e)}"


class ChatApp:
    """Основное приложение чата"""
    
    def __init__(self):
        self.root = tk.Tk()
        self.ai_model = AIModel()
        self.chat_history = []
        self.setup_ui()
        self.setup_styles()
        
    def setup_ui(self):
        """Настройка интерфейса"""
        self.root.title("🤖 AI Chat - Дообученная модель")
        self.root.geometry("1000x700")
        self.root.configure(bg="#0d1117")
        
        # Главное меню
        self.create_menu()
        
        # Основной фрейм
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Панель статуса модели
        self.create_status_panel(main_frame)
        
        # Область чата
        self.create_chat_area(main_frame)
        
        # Панель ввода
        self.create_input_panel(main_frame)
        
        # Боковая панель с настройками
        self.create_settings_panel(main_frame)
        
    def setup_styles(self):
        """Настройка стилей"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Темная тема
        style.configure('TFrame', background='#0d1117')
        style.configure('TLabel', background='#0d1117', foreground='#f0f6fc')
        style.configure('TButton', background='#21262d', foreground='#f0f6fc')
        style.configure('TEntry', background='#21262d', foreground='#f0f6fc')
        style.configure('TText', background='#0d1117', foreground='#f0f6fc')
        
    def create_menu(self):
        """Создание меню"""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # Файл
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Файл", menu=file_menu)
        file_menu.add_command(label="Сохранить чат", command=self.save_chat)
        file_menu.add_command(label="Загрузить чат", command=self.load_chat)
        file_menu.add_separator()
        file_menu.add_command(label="Выход", command=self.root.quit)
        
        # Модель
        model_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Модель", menu=model_menu)
        model_menu.add_command(label="Загрузить модель", command=self.load_model)
        model_menu.add_command(label="Перезагрузить модель", command=self.reload_model)
        
        # Помощь
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Помощь", menu=help_menu)
        help_menu.add_command(label="О программе", command=self.show_about)
        
    def create_status_panel(self, parent):
        """Панель статуса модели"""
        status_frame = ttk.Frame(parent)
        status_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.status_label = ttk.Label(status_frame, text="🔴 Модель не загружена", font=("Arial", 10, "bold"))
        self.status_label.pack(side=tk.LEFT)
        
        self.load_button = ttk.Button(status_frame, text="Загрузить модель", command=self.load_model)
        self.load_button.pack(side=tk.RIGHT)
        
    def create_chat_area(self, parent):
        """Область чата"""
        chat_frame = ttk.Frame(parent)
        chat_frame.pack(fill=tk.BOTH, expand=True)
        
        # Текстовая область для чата
        self.chat_text = scrolledtext.ScrolledText(
            chat_frame,
            wrap=tk.WORD,
            width=80,
            height=25,
            bg="#0d1117",
            fg="#f0f6fc",
            font=("Arial", 11),
            insertbackground="#f0f6fc"
        )
        self.chat_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Настройка подсветки
        self.highlighter = CodeHighlighter(self.chat_text)
        
        # Контекстное меню для чата
        self.create_chat_context_menu()
        
    def create_input_panel(self, parent):
        """Панель ввода"""
        input_frame = ttk.Frame(parent)
        input_frame.pack(fill=tk.X, pady=(10, 0))
        
        # Поле ввода
        self.input_text = tk.Text(
            input_frame,
            height=3,
            bg="#21262d",
            fg="#f0f6fc",
            font=("Arial", 11),
            insertbackground="#f0f6fc",
            wrap=tk.WORD
        )
        self.input_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Кнопки
        buttons_frame = ttk.Frame(input_frame)
        buttons_frame.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.send_button = ttk.Button(buttons_frame, text="Отправить", command=self.send_message)
        self.send_button.pack(fill=tk.X, pady=(0, 5))
        
        self.clear_button = ttk.Button(buttons_frame, text="Очистить", command=self.clear_chat)
        self.clear_button.pack(fill=tk.X)
        
        # Привязка Enter
        self.input_text.bind("<Control-Return>", lambda e: self.send_message())
        
    def create_settings_panel(self, parent):
        """Боковая панель настроек"""
        settings_frame = ttk.LabelFrame(parent, text="Настройки генерации", padding=10)
        settings_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        
        # Temperature
        ttk.Label(settings_frame, text="Temperature:").pack(anchor=tk.W)
        self.temperature_var = tk.DoubleVar(value=0.7)
        temperature_scale = ttk.Scale(settings_frame, from_=0.1, to=1.0, variable=self.temperature_var, orient=tk.HORIZONTAL)
        temperature_scale.pack(fill=tk.X, pady=(0, 10))
        
        # Max length
        ttk.Label(settings_frame, text="Max Length:").pack(anchor=tk.W)
        self.max_length_var = tk.IntVar(value=512)
        max_length_scale = ttk.Scale(settings_frame, from_=256, to=1024, variable=self.max_length_var, orient=tk.HORIZONTAL)
        max_length_scale.pack(fill=tk.X, pady=(0, 10))
        
        # Быстрые команды
        ttk.Label(settings_frame, text="Быстрые команды:", font=("Arial", 10, "bold")).pack(anchor=tk.W, pady=(10, 5))
        
        quick_commands = [
            "Напиши функцию",
            "Объясни код",
            "Найди ошибку",
            "Оптимизируй код",
            "Добавь комментарии"
        ]
        
        for cmd in quick_commands:
            btn = ttk.Button(settings_frame, text=cmd, 
                           command=lambda c=cmd: self.insert_quick_command(c))
            btn.pack(fill=tk.X, pady=2)
        
    def create_chat_context_menu(self):
        """Контекстное меню для чата"""
        self.context_menu = tk.Menu(self.root, tearoff=0)
        self.context_menu.add_command(label="Копировать", command=self.copy_text)
        self.context_menu.add_command(label="Копировать код", command=self.copy_code)
        self.context_menu.add_separator()
        self.context_menu.add_command(label="Очистить чат", command=self.clear_chat)
        
        self.chat_text.bind("<Button-3>", self.show_context_menu)
        
    def show_context_menu(self, event):
        """Показ контекстного меню"""
        try:
            self.context_menu.tk_popup(event.x_root, event.y_root)
        finally:
            self.context_menu.grab_release()
            
    def copy_text(self):
        """Копирование выделенного текста"""
        try:
            selected_text = self.chat_text.selection_get()
            self.root.clipboard_clear()
            self.root.clipboard_append(selected_text)
        except tk.TclError:
            pass
    
    def copy_code(self):
        """Копирование кода из сообщения"""
        try:
            selected_text = self.chat_text.selection_get()
            # Извлекаем код между ```
            code_blocks = re.findall(r'```(?:python)?\n?(.*?)\n?```', selected_text, re.DOTALL)
            if code_blocks:
                code = '\n'.join(code_blocks)
                self.root.clipboard_clear()
                self.root.clipboard_append(code)
            else:
                self.copy_text()
        except tk.TclError:
            pass
    
    def insert_quick_command(self, command):
        """Вставка быстрой команды"""
        self.input_text.delete(1.0, tk.END)
        self.input_text.insert(1.0, command)
        
    def load_model(self):
        """Загрузка модели в отдельном потоке"""
        def load_thread():
            self.load_button.config(state='disabled', text='Загрузка...')
            
            def update_status(message):
                self.root.after(0, lambda: self.status_label.config(text=message))
            
            success = self.ai_model.load_model(update_status)
            
            if success:
                self.root.after(0, lambda: self.status_label.config(text="🟢 Модель загружена"))
                self.root.after(0, lambda: self.load_button.config(state='normal', text='Перезагрузить'))
                self.root.after(0, lambda: self.add_system_message("✅ Модель успешно загружена! Можете начать общение."))
            else:
                self.root.after(0, lambda: self.status_label.config(text="🔴 Ошибка загрузки"))
                self.root.after(0, lambda: self.load_button.config(state='normal', text='Загрузить модель'))
        
        threading.Thread(target=load_thread, daemon=True).start()
        
    def reload_model(self):
        """Перезагрузка модели"""
        self.ai_model.is_loaded = False
        self.load_model()
        
    def send_message(self):
        """Отправка сообщения"""
        message = self.input_text.get(1.0, tk.END).strip()
        if not message:
            return
        
        if not self.ai_model.is_loaded:
            messagebox.showwarning("Предупреждение", "Сначала загрузите модель!")
            return
        
        # Очищаем поле ввода
        self.input_text.delete(1.0, tk.END)
        
        # Добавляем сообщение пользователя
        self.add_user_message(message)
        
        # Генерируем ответ в отдельном потоке
        def generate_thread():
            self.root.after(0, lambda: self.add_system_message("🤖 Думаю..."))
            
            response = self.ai_model.generate_response(
                message,
                max_length=int(self.max_length_var.get()),
                temperature=self.temperature_var.get()
            )
            
            self.root.after(0, lambda: self.remove_last_system_message())
            self.root.after(0, lambda: self.add_ai_message(response))
        
        threading.Thread(target=generate_thread, daemon=True).start()
        
    def add_user_message(self, message):
        """Добавление сообщения пользователя"""
        timestamp = datetime.now().strftime("%H:%M")
        self.chat_text.insert(tk.END, f"\n👤 Вы [{timestamp}]:\n", "user_header")
        self.chat_text.insert(tk.END, f"{message}\n", "user_message")
        self.chat_text.see(tk.END)
        
        # Настройка тегов
        self.chat_text.tag_configure("user_header", foreground="#58a6ff", font=("Arial", 10, "bold"))
        self.chat_text.tag_configure("user_message", foreground="#f0f6fc")
        
        self.chat_history.append({"role": "user", "content": message, "timestamp": timestamp})
        
    def add_ai_message(self, message):
        """Добавление сообщения AI"""
        timestamp = datetime.now().strftime("%H:%M")
        self.chat_text.insert(tk.END, f"\n🤖 AI [{timestamp}]:\n", "ai_header")
        
        # Обработка кода в сообщении
        self.format_ai_message(message)
        
        self.chat_text.see(tk.END)
        
        # Настройка тегов
        self.chat_text.tag_configure("ai_header", foreground="#7ee787", font=("Arial", 10, "bold"))
        self.chat_text.tag_configure("ai_message", foreground="#f0f6fc")
        
        self.chat_history.append({"role": "assistant", "content": message, "timestamp": timestamp})
        
    def format_ai_message(self, message):
        """Форматирование сообщения AI с подсветкой кода"""
        # Разбиваем сообщение на части (текст и код)
        parts = re.split(r'(```(?:python)?\n?.*?\n?```)', message, flags=re.DOTALL)
        
        for part in parts:
            if part.startswith('```') and part.endswith('```'):
                # Это блок кода
                code = part[3:-3].strip()
                if code.startswith('python\n'):
                    code = code[7:]
                
                start_index = self.chat_text.index(tk.END)
                self.chat_text.insert(tk.END, f"\n{code}\n", "code_block")
                end_index = self.chat_text.index(tk.END)
                
                # Подсвечиваем код
                self.highlighter.highlight_code(start_index, end_index)
            else:
                # Обычный текст
                self.chat_text.insert(tk.END, part, "ai_message")
    
    def add_system_message(self, message):
        """Добавление системного сообщения"""
        self.chat_text.insert(tk.END, f"\n💬 {message}\n", "system_message")
        self.chat_text.tag_configure("system_message", foreground="#8b949e", font=("Arial", 9, "italic"))
        self.chat_text.see(tk.END)
        
    def remove_last_system_message(self):
        """Удаление последнего системного сообщения"""
        content = self.chat_text.get(1.0, tk.END)
        lines = content.split('\n')
        
        # Ищем последнее системное сообщение
        for i in range(len(lines) - 1, -1, -1):
            if lines[i].startswith('💬 '):
                # Удаляем эту строку
                line_start = f"{i+1}.0"
                line_end = f"{i+2}.0"
                self.chat_text.delete(line_start, line_end)
                break
                
    def clear_chat(self):
        """Очистка чата"""
        self.chat_text.delete(1.0, tk.END)
        self.chat_history = []
        self.add_system_message("Чат очищен. Начните новый разговор!")
        
    def save_chat(self):
        """Сохранение чата"""
        if not self.chat_history:
            messagebox.showinfo("Информация", "Нет сообщений для сохранения")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(self.chat_history, f, ensure_ascii=False, indent=2)
                messagebox.showinfo("Успех", "Чат сохранен!")
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось сохранить: {e}")
                
    def load_chat(self):
        """Загрузка чата"""
        filename = filedialog.askopenfilename(
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                with open(filename, 'r', encoding='utf-8') as f:
                    self.chat_history = json.load(f)
                
                # Восстанавливаем чат
                self.chat_text.delete(1.0, tk.END)
                for msg in self.chat_history:
                    if msg['role'] == 'user':
                        self.add_user_message(msg['content'])
                    else:
                        self.add_ai_message(msg['content'])
                
                messagebox.showinfo("Успех", "Чат загружен!")
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось загрузить: {e}")
    
    def show_about(self):
        """Показ информации о программе"""
        about_text = """
🤖 AI Chat Application

Современное приложение для общения с дообученной AI моделью.

Возможности:
• Подсветка синтаксиса кода
• Сохранение и загрузка чатов
• Настройка параметров генерации
• Поддержка DirectML (AMD GPU)
• Быстрые команды
• Темная тема

Автор: AI Assistant
Версия: 1.0
        """
        messagebox.showinfo("О программе", about_text)
        
    def run(self):
        """Запуск приложения"""
        # Автоматическая загрузка модели при старте
        self.root.after(1000, self.load_model)
        
        self.add_system_message("🚀 Добро пожаловать в AI Chat!")
        self.add_system_message("Загружаем дообученную модель...")
        
        self.root.mainloop()


def main():
    """Главная функция"""
    try:
        app = ChatApp()
        app.run()
    except Exception as e:
        messagebox.showerror("Критическая ошибка", f"Не удалось запустить приложение: {e}")


if __name__ == "__main__":
    main()
