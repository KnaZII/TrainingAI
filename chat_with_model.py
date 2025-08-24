#!/usr/bin/env python3
"""
Простой чат с дообученной моделью
"""

import os
import torch
from pathlib import Path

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


def load_model():
    """Загрузка дообученной модели"""
    
    # Ищем обученную модель
    output_dir = Path("outputs")
    directml_folders = list(output_dir.glob("directml_*"))
    if not directml_folders:
        print("❌ Обученная модель не найдена!")
        return None, None, None
    
    # Берем последнюю обученную модель
    latest_folder = max(directml_folders, key=lambda x: x.stat().st_mtime)
    trained_model_path = latest_folder / "final_model"
    
    print(f"🔍 Используем модель: {trained_model_path}")
    
    # Определяем устройство
    if use_directml and torch_directml.is_available():
        device = torch_directml.device()
        print(f"🎮 Используем DirectML: {device}")
    else:
        device = torch.device("cpu")
        print("💻 Используем CPU")
    
    print("🚀 Загружаем модель...")
    
    # Токенизатор
    tokenizer = AutoTokenizer.from_pretrained(
        str(trained_model_path),
        trust_remote_code=True
    )
    
    # Базовая модель
    base_model = AutoModelForCausalLM.from_pretrained(
        "deepseek-coder-1.3b-instruct",
        torch_dtype=torch.float32 if use_directml else torch.float16,
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )
    
    # LoRA модель
    model = PeftModel.from_pretrained(base_model, str(trained_model_path))
    model = model.to(device)
    model.eval()
    
    print("✅ Модель загружена!")
    return model, tokenizer, device


def generate_response(model, tokenizer, device, prompt):
    """Генерация ответа"""
    
    # Форматируем промпт
    formatted_prompt = f"### Instruction:\n{prompt}\n\n### Response:\n"
    
    # Токенизируем
    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=256
    ).to(device)
    
    # Генерируем
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=512,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1
        )
    
    # Декодируем
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Извлекаем ответ
    if "### Response:\n" in full_response:
        response = full_response.split("### Response:\n")[1].strip()
    else:
        response = full_response.strip()
    
    return response


def main():
    print("=" * 60)
    print("🤖 ЧАТ С ВАШЕЙ ДООБУЧЕННОЙ МОДЕЛЬЮ")
    print("=" * 60)
    
    # Загружаем модель
    model, tokenizer, device = load_model()
    if model is None:
        return
    
    print("\n💬 Начинаем чат! (введите 'quit' для выхода)")
    print("-" * 60)
    
    while True:
        try:
            # Получаем вопрос
            user_input = input("\n👤 Вы: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'выход', 'q']:
                print("👋 До свидания!")
                break
            
            if not user_input:
                continue
            
            print("🤖 Думаю...")
            
            # Генерируем ответ
            response = generate_response(model, tokenizer, device, user_input)
            
            print(f"🤖 Модель: {response}")
            
        except KeyboardInterrupt:
            print("\n👋 До свидания!")
            break
        except Exception as e:
            print(f"❌ Ошибка: {e}")


if __name__ == "__main__":
    main()
