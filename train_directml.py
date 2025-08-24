#!/usr/bin/env python3
"""
Скрипт для дообучения моделей с поддержкой DirectML (AMD GPU)
"""

import os
import json
import torch
import argparse
from pathlib import Path
from datetime import datetime

# Настройка DirectML
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Отключаем CUDA
import torch_directml

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model

import warnings
warnings.filterwarnings("ignore")


def load_dataset(dataset_path, dataset_type="instruction"):
    """Загрузка и форматирование датасета"""
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    formatted_data = []
    
    for item in data:
        if dataset_type == "instruction":
            instruction = item.get('instruction', '')
            input_text = item.get('input', '')
            output = item.get('output', item.get('response', ''))
            
            if input_text:
                text = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
            else:
                text = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
                
        elif dataset_type == "chat":
            messages = item.get('messages', [])
            conversation = []
            
            for msg in messages:
                role = msg.get('role', '')
                content = msg.get('content', '')
                
                if role == 'user':
                    conversation.append(f"User: {content}")
                elif role == 'assistant':
                    conversation.append(f"Assistant: {content}")
                elif role == 'system':
                    conversation.append(f"System: {content}")
            
            text = "\n".join(conversation)
            
        else:  # completion
            text = item.get('text', item.get('content', ''))
        
        formatted_data.append({"text": text})
    
    return Dataset.from_list(formatted_data)


def tokenize_dataset(dataset, tokenizer, max_length=512):
    """Токенизация датасета"""
    
    def tokenize_function(examples):
        # Токенизируем тексты
        result = tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors=None
        )
        
        # Копируем input_ids в labels для обучения языковой модели
        result["labels"] = result["input_ids"].copy()
        
        return result
    
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names
    )
    
    return tokenized_dataset


def setup_model_and_tokenizer(model_path, use_directml=True):
    """Загрузка модели и токенизатора с поддержкой DirectML"""
    
    print(f"🚀 Загружаем модель: {model_path}")
    
    # Определяем устройство
    if use_directml and torch_directml.is_available():
        device = torch_directml.device()
        print(f"🎮 Используем DirectML устройство: {device}")
    else:
        device = torch.device("cpu")
        print("💻 Используем CPU")
    
    # Токенизатор
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Модель
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float32,  # DirectML лучше работает с float32
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )
    
    # Перемещаем модель на DirectML устройство
    if use_directml and torch_directml.is_available():
        model = model.to(device)
    
    return model, tokenizer, device


def setup_lora(model, lora_r=8, lora_alpha=16, lora_dropout=0.1):
    """Настройка LoRA (уменьшенные параметры для AMD GPU)"""
    
    print("⚡ Настраиваем LoRA...")
    
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "v_proj"],  # Меньше модулей для AMD
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    return model


# Убираем кастомный Trainer - стандартный должен работать с DirectML


def train_model(
    model_path="deepseek-coder-1.3b-instruct",
    dataset_path="datasets/instruction_dataset.json",
    dataset_type="instruction",
    output_dir="outputs",
    method="lora",
    num_epochs=3,
    batch_size=2,  # Меньший батч для AMD
    gradient_accumulation_steps=8,  # Больше накопления
    learning_rate=1e-4,  # Меньший LR
    max_length=256,  # Меньшая длина для AMD
    use_directml=True
):
    """Основная функция обучения с DirectML"""
    
    # Создаем директорию для результатов
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = Path(output_dir) / f"directml_{timestamp}"
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("🚀 Начинаем обучение с DirectML...")
    print(f"📁 Результаты будут сохранены в: {output_path}")
    
    # Проверяем доступность DirectML
    if use_directml and not torch_directml.is_available():
        print("⚠️  DirectML недоступен, используем CPU")
        use_directml = False
    
    # Загружаем модель и токенизатор
    model, tokenizer, device = setup_model_and_tokenizer(model_path, use_directml)
    
    # Настраиваем LoRA
    if method in ["lora", "qlora"]:
        model = setup_lora(model)
    
    # НЕ включаем gradient checkpointing для DirectML (может вызывать проблемы)
    # model.gradient_checkpointing_enable()
    
    # Загружаем и обрабатываем датасет
    print("📊 Загружаем датасет...")
    dataset = load_dataset(dataset_path, dataset_type)
    print(f"Размер датасета: {len(dataset)} примеров")
    
    # Используем весь датасет для обучения (без eval для простоты)
    train_dataset = dataset
    
    # Токенизируем
    print("🔤 Токенизируем данные...")
    train_dataset = tokenize_dataset(train_dataset, tokenizer, max_length)
    print(f"Train: {len(train_dataset)} примеров")
    
    # Настройки обучения (оптимизированные для DirectML)
    training_args = TrainingArguments(
        output_dir=str(output_path),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        warmup_ratio=0.1,
        learning_rate=learning_rate,
        weight_decay=0.01,
        
        # Отключаем fp16 для DirectML
        fp16=False,
        bf16=False,
        
        # Отключаем gradient checkpointing
        gradient_checkpointing=False,
        
        optim="adamw_torch",
        lr_scheduler_type="linear",  # Линейный планировщик работает лучше
        
        logging_steps=5,
        save_steps=50,
        save_total_limit=2,
        
        # Отключаем eval
        eval_strategy="no",
        
        remove_unused_columns=False,
        report_to=[],
        seed=42,
        
        # Дополнительные настройки для стабильности
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        max_grad_norm=1.0,
    )
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
        pad_to_multiple_of=None  # Отключаем для DirectML
    )
    
    # Создаем стандартный Trainer (работает с DirectML автоматически)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    
    # Обучение
    print("🎯 Начинаем обучение...")
    try:
        trainer.train()
    except Exception as e:
        print(f"❌ Ошибка при обучении: {e}")
        print("💡 Попробуйте уменьшить batch_size или max_length")
        return None
    
    # Сохраняем модель
    print("💾 Сохраняем модель...")
    trainer.save_model(str(output_path / "final_model"))
    tokenizer.save_pretrained(str(output_path / "final_model"))
    
    print(f"✅ Обучение завершено! Модель сохранена в: {output_path / 'final_model'}")
    
    return trainer


def main():
    parser = argparse.ArgumentParser(description="Обучение с DirectML для AMD GPU")
    
    parser.add_argument("--model_path", type=str, default="deepseek-coder-1.3b-instruct",
                       help="Путь к модели")
    parser.add_argument("--dataset_path", type=str, required=True,
                       help="Путь к датасету")
    parser.add_argument("--dataset_type", type=str, default="instruction",
                       choices=["instruction", "chat", "completion"],
                       help="Тип датасета")
    parser.add_argument("--output_dir", type=str, default="outputs",
                       help="Директория для сохранения")
    parser.add_argument("--method", type=str, default="lora",
                       choices=["full", "lora"],
                       help="Метод обучения")
    parser.add_argument("--num_epochs", type=int, default=3,
                       help="Количество эпох")
    parser.add_argument("--batch_size", type=int, default=2,
                       help="Размер батча")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8,
                       help="Шаги накопления градиентов")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                       help="Скорость обучения")
    parser.add_argument("--max_length", type=int, default=256,
                       help="Максимальная длина")
    parser.add_argument("--no_directml", action="store_true",
                       help="Отключить DirectML (использовать CPU)")
    
    args = parser.parse_args()
    
    # Запускаем обучение
    train_model(
        model_path=args.model_path,
        dataset_path=args.dataset_path,
        dataset_type=args.dataset_type,
        output_dir=args.output_dir,
        method=args.method,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        use_directml=not args.no_directml
    )


if __name__ == "__main__":
    main()
