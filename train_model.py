#!/usr/bin/env python3
"""
Универсальный скрипт для дообучения языковых моделей
Поддерживает различные методы: SFT, LoRA, QLoRA, полное дообучение
"""

import os
import json
import torch
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Union
from dataclasses import dataclass, field
from datetime import datetime

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
    TrainerCallback
)
from datasets import Dataset, load_dataset
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel
)
import warnings
warnings.filterwarnings("ignore")


@dataclass
class ModelConfig:
    """Конфигурация модели"""
    model_name: str = "deepseek-ai/deepseek-coder-1.3b-instruct"
    model_path: Optional[str] = "deepseek-coder-1.3b-instruct"
    use_flash_attention: bool = False
    trust_remote_code: bool = True
    device_map: str = "auto"
    torch_dtype: str = "float16"  # float16, bfloat16, float32
    
    # Квантизация
    use_4bit: bool = False
    use_8bit: bool = False
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True


@dataclass
class DataConfig:
    """Конфигурация данных"""
    dataset_path: str = "datasets/train.json"
    dataset_type: str = "instruction"  # instruction, chat, completion
    max_length: int = 2048
    train_split: float = 0.9
    shuffle: bool = True
    seed: int = 42
    
    # Форматы данных
    instruction_template: str = "### Instruction:\n{instruction}\n\n### Response:\n{response}"
    chat_template: str = "User: {user}\nAssistant: {assistant}"
    completion_template: str = "{text}"


@dataclass
class TrainConfig:
    """Конфигурация обучения"""
    output_dir: str = "outputs"
    method: str = "lora"  # full, lora, qlora
    
    # Основные параметры
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    
    # LoRA параметры
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"])
    
    # Оптимизация
    gradient_checkpointing: bool = True
    fp16: bool = True
    bf16: bool = False
    optim: str = "adamw_torch"
    lr_scheduler_type: str = "cosine"
    
    # Сохранение и логирование
    save_steps: int = 100
    eval_steps: int = 100
    logging_steps: int = 10
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "loss"
    
    # Дополнительно
    max_grad_norm: float = 1.0
    seed: int = 42
    resume_from_checkpoint: Optional[str] = None
    push_to_hub: bool = False
    hub_model_id: Optional[str] = None


class DatasetProcessor:
    """Обработчик датасетов"""
    
    def __init__(self, config: DataConfig, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        
    def load_dataset(self) -> Dataset:
        """Загрузка датасета из файла"""
        path = Path(self.config.dataset_path)
        
        if path.suffix == '.json':
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        elif path.suffix == '.jsonl':
            data = []
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    data.append(json.loads(line))
        else:
            # Попытка загрузить из HuggingFace
            dataset = load_dataset(str(path))
            return dataset
        
        # Преобразование в Dataset
        dataset = Dataset.from_list(data)
        return dataset
    
    def format_instruction(self, example: Dict) -> str:
        """Форматирование instruction-данных"""
        instruction = example.get('instruction', '')
        input_text = example.get('input', '')
        output = example.get('output', example.get('response', ''))
        
        if input_text:
            full_instruction = f"{instruction}\n\nInput: {input_text}"
        else:
            full_instruction = instruction
        
        text = self.config.instruction_template.format(
            instruction=full_instruction,
            response=output
        )
        return text
    
    def format_chat(self, example: Dict) -> str:
        """Форматирование chat-данных"""
        messages = example.get('messages', [])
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
        
        return "\n".join(conversation)
    
    def format_completion(self, example: Dict) -> str:
        """Форматирование completion-данных"""
        text = example.get('text', example.get('content', ''))
        return self.config.completion_template.format(text=text)
    
    def preprocess_dataset(self, dataset: Dataset) -> Dataset:
        """Предобработка датасета"""
        
        def tokenize_function(examples):
            # Обработка батча примеров
            texts = []
            
            # Проверяем, является ли examples словарем (батч) или списком
            if isinstance(examples, dict):
                # Батч - берем все ключи и обрабатываем как список словарей
                batch_size = len(next(iter(examples.values())))
                for i in range(batch_size):
                    example = {key: values[i] for key, values in examples.items()}
                    
                    if self.config.dataset_type == 'instruction':
                        texts.append(self.format_instruction(example))
                    elif self.config.dataset_type == 'chat':
                        texts.append(self.format_chat(example))
                    else:  # completion
                        texts.append(self.format_completion(example))
            else:
                # Список примеров
                for example in examples:
                    if self.config.dataset_type == 'instruction':
                        texts.append(self.format_instruction(example))
                    elif self.config.dataset_type == 'chat':
                        texts.append(self.format_chat(example))
                    else:  # completion
                        texts.append(self.format_completion(example))
            
            # Токенизация
            model_inputs = self.tokenizer(
                texts,
                max_length=self.config.max_length,
                truncation=True,
                padding="max_length",
                return_tensors=None
            )
            
            # Для обучения языковой модели labels = input_ids
            model_inputs["labels"] = model_inputs["input_ids"].copy()
            
            return model_inputs
        
        # Применение токенизации
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names,
            desc="Tokenizing dataset"
        )
        
        return tokenized_dataset
    
    def prepare_datasets(self):
        """Подготовка train и eval датасетов"""
        dataset = self.load_dataset()
        
        # Разделение на train/eval
        if self.config.train_split < 1.0:
            split_dataset = dataset.train_test_split(
                test_size=1-self.config.train_split,
                shuffle=self.config.shuffle,
                seed=self.config.seed
            )
            train_dataset = split_dataset['train']
            eval_dataset = split_dataset['test']
        else:
            train_dataset = dataset
            eval_dataset = None
        
        # Предобработка
        train_dataset = self.preprocess_dataset(train_dataset)
        if eval_dataset:
            eval_dataset = self.preprocess_dataset(eval_dataset)
        
        return train_dataset, eval_dataset


class ModelTrainer:
    """Основной класс для обучения модели"""
    
    def __init__(
        self,
        model_config: ModelConfig,
        data_config: DataConfig,
        train_config: TrainConfig
    ):
        self.model_config = model_config
        self.data_config = data_config
        self.train_config = train_config
        
        # Создание директории для вывода
        self.output_dir = Path(train_config.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Сохранение конфигурации
        self.save_configs()
    
    def save_configs(self):
        """Сохранение всех конфигураций"""
        config_dir = self.output_dir / "configs"
        config_dir.mkdir(exist_ok=True)
        
        configs = {
            "model": self.model_config.__dict__,
            "data": self.data_config.__dict__,
            "train": self.train_config.__dict__
        }
        
        with open(config_dir / "config.json", 'w', encoding='utf-8') as f:
            json.dump(configs, f, indent=2, ensure_ascii=False, default=str)
    
    def setup_model_and_tokenizer(self):
        """Инициализация модели и токенизатора"""
        print(f"Loading model: {self.model_config.model_name}")
        
        # Токенизатор
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_config.model_path or self.model_config.model_name,
            trust_remote_code=self.model_config.trust_remote_code,
            use_fast=True
        )
        
        # Добавление pad токена если его нет
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Конфигурация квантизации
        bnb_config = None
        if self.train_config.method == "qlora" or self.model_config.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=getattr(torch, self.model_config.bnb_4bit_compute_dtype),
                bnb_4bit_quant_type=self.model_config.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=self.model_config.bnb_4bit_use_double_quant
            )
        elif self.model_config.use_8bit:
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        
        # Загрузка модели
        model_kwargs = {
            "pretrained_model_name_or_path": self.model_config.model_path or self.model_config.model_name,
            "trust_remote_code": self.model_config.trust_remote_code,
            "device_map": self.model_config.device_map,
        }
        
        # Установка dtype
        if not bnb_config:
            if self.model_config.torch_dtype == "float16":
                model_kwargs["torch_dtype"] = torch.float16
            elif self.model_config.torch_dtype == "bfloat16":
                model_kwargs["torch_dtype"] = torch.bfloat16
            else:
                model_kwargs["torch_dtype"] = torch.float32
        else:
            model_kwargs["quantization_config"] = bnb_config
        
        self.model = AutoModelForCausalLM.from_pretrained(**model_kwargs)
        
        # Настройка LoRA если нужно
        if self.train_config.method in ["lora", "qlora"]:
            self.setup_lora()
        
        # Включение gradient checkpointing
        if self.train_config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
    
    def setup_lora(self):
        """Настройка LoRA"""
        print("Setting up LoRA...")
        
        # Подготовка модели для обучения с квантизацией
        if self.train_config.method == "qlora":
            self.model = prepare_model_for_kbit_training(self.model)
        
        # Конфигурация LoRA
        lora_config = LoraConfig(
            r=self.train_config.lora_r,
            lora_alpha=self.train_config.lora_alpha,
            lora_dropout=self.train_config.lora_dropout,
            target_modules=self.train_config.lora_target_modules,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        
        # Применение LoRA
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
    
    def setup_training_args(self):
        """Настройка аргументов обучения"""
        return TrainingArguments(
            output_dir=str(self.output_dir),
            num_train_epochs=self.train_config.num_epochs,
            per_device_train_batch_size=self.train_config.batch_size,
            per_device_eval_batch_size=self.train_config.batch_size,
            gradient_accumulation_steps=self.train_config.gradient_accumulation_steps,
            warmup_ratio=self.train_config.warmup_ratio,
            learning_rate=self.train_config.learning_rate,
            weight_decay=self.train_config.weight_decay,
            
            # Оптимизация
            fp16=self.train_config.fp16 and not self.train_config.bf16,
            bf16=self.train_config.bf16,
            gradient_checkpointing=self.train_config.gradient_checkpointing,
            optim=self.train_config.optim,
            lr_scheduler_type=self.train_config.lr_scheduler_type,
            max_grad_norm=self.train_config.max_grad_norm,
            
            # Логирование и сохранение
            logging_dir=str(self.output_dir / "logs"),
            logging_steps=self.train_config.logging_steps,
            save_steps=self.train_config.save_steps,
            eval_steps=self.train_config.eval_steps,
            evaluation_strategy="steps" if self.train_config.eval_steps else "no",
            save_total_limit=self.train_config.save_total_limit,
            load_best_model_at_end=self.train_config.load_best_model_at_end,
            metric_for_best_model=self.train_config.metric_for_best_model,
            greater_is_better=False,
            
            # Дополнительно
            seed=self.train_config.seed,
            remove_unused_columns=False,
            push_to_hub=self.train_config.push_to_hub,
            hub_model_id=self.train_config.hub_model_id,
            report_to=["tensorboard"],
            ddp_find_unused_parameters=False if self.train_config.method != "full" else None,
        )
    
    def train(self):
        """Основной метод обучения"""
        print("Starting training process...")
        
        # Инициализация модели и токенизатора
        self.setup_model_and_tokenizer()
        
        # Подготовка данных
        processor = DatasetProcessor(self.data_config, self.tokenizer)
        train_dataset, eval_dataset = processor.prepare_datasets()
        
        print(f"Train dataset size: {len(train_dataset)}")
        if eval_dataset:
            print(f"Eval dataset size: {len(eval_dataset)}")
        
        # Настройка аргументов обучения
        training_args = self.setup_training_args()
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
            pad_to_multiple_of=8
        )
        
        # Callbacks
        callbacks = []
        if eval_dataset and self.train_config.load_best_model_at_end:
            callbacks.append(EarlyStoppingCallback(early_stopping_patience=3))
        
        # Создание Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer,
            callbacks=callbacks,
        )
        
        # Обучение
        if self.train_config.resume_from_checkpoint:
            trainer.train(resume_from_checkpoint=self.train_config.resume_from_checkpoint)
        else:
            trainer.train()
        
        # Сохранение финальной модели
        print(f"Saving final model to {self.output_dir / 'final_model'}")
        trainer.save_model(str(self.output_dir / "final_model"))
        self.tokenizer.save_pretrained(str(self.output_dir / "final_model"))
        
        # Сохранение метрик
        if trainer.state.log_history:
            with open(self.output_dir / "training_history.json", 'w') as f:
                json.dump(trainer.state.log_history, f, indent=2)
        
        print(f"Training completed! Model saved to {self.output_dir}")
        return trainer
    
    def merge_and_save(self, model_path: str = None):
        """Слияние LoRA весов с основной моделью"""
        if self.train_config.method not in ["lora", "qlora"]:
            print("Merging is only applicable for LoRA models")
            return
        
        print("Merging LoRA weights with base model...")
        
        # Путь к сохраненной модели
        if model_path is None:
            model_path = str(self.output_dir / "final_model")
        
        # Загрузка базовой модели
        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_config.model_path or self.model_config.model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=self.model_config.trust_remote_code
        )
        
        # Загрузка LoRA весов
        model = PeftModel.from_pretrained(base_model, model_path)
        
        # Слияние
        model = model.merge_and_unload()
        
        # Сохранение объединенной модели
        merged_path = self.output_dir / "merged_model"
        model.save_pretrained(str(merged_path))
        self.tokenizer.save_pretrained(str(merged_path))
        
        print(f"Merged model saved to {merged_path}")


def main():
    parser = argparse.ArgumentParser(description="Universal LLM Fine-tuning Script")
    
    # Model arguments
    parser.add_argument("--model_name", type=str, default="deepseek-ai/deepseek-coder-1.3b-instruct",
                       help="Model name from HuggingFace or local path")
    parser.add_argument("--model_path", type=str, default="deepseek-coder-1.3b-instruct",
                       help="Local model path (default: deepseek-coder-1.3b-instruct)")
    parser.add_argument("--use_flash_attention", action="store_true",
                       help="Use Flash Attention 2")
    
    # Data arguments
    parser.add_argument("--dataset_path", type=str, required=True,
                       help="Path to dataset file (json/jsonl)")
    parser.add_argument("--dataset_type", type=str, default="instruction",
                       choices=["instruction", "chat", "completion"],
                       help="Type of dataset format")
    parser.add_argument("--max_length", type=int, default=2048,
                       help="Maximum sequence length")
    parser.add_argument("--train_split", type=float, default=0.9,
                       help="Train/eval split ratio")
    
    # Training arguments
    parser.add_argument("--output_dir", type=str, default="outputs",
                       help="Output directory")
    parser.add_argument("--method", type=str, default="lora",
                       choices=["full", "lora", "qlora"],
                       help="Training method")
    parser.add_argument("--num_epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4,
                       help="Batch size per device")
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                       help="Learning rate")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4,
                       help="Gradient accumulation steps")
    
    # LoRA arguments
    parser.add_argument("--lora_r", type=int, default=16,
                       help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32,
                       help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1,
                       help="LoRA dropout")
    
    # Additional arguments
    parser.add_argument("--fp16", action="store_true",
                       help="Use FP16 training")
    parser.add_argument("--bf16", action="store_true",
                       help="Use BF16 training")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True,
                       help="Use gradient checkpointing")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                       help="Resume from checkpoint")
    parser.add_argument("--push_to_hub", action="store_true",
                       help="Push model to HuggingFace Hub")
    parser.add_argument("--hub_model_id", type=str, default=None,
                       help="HuggingFace Hub model ID")
    parser.add_argument("--merge_after_training", action="store_true",
                       help="Merge LoRA weights after training")
    
    args = parser.parse_args()
    
    # Создание конфигураций
    model_config = ModelConfig(
        model_name=args.model_name,
        model_path=args.model_path,
        use_flash_attention=args.use_flash_attention,
        use_4bit=(args.method == "qlora"),
    )
    
    data_config = DataConfig(
        dataset_path=args.dataset_path,
        dataset_type=args.dataset_type,
        max_length=args.max_length,
        train_split=args.train_split,
    )
    
    train_config = TrainConfig(
        output_dir=args.output_dir,
        method=args.method,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        fp16=args.fp16,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        resume_from_checkpoint=args.resume_from_checkpoint,
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
    )
    
    # Создание и запуск тренера
    trainer = ModelTrainer(model_config, data_config, train_config)
    trainer.train()
    
    # Слияние весов если нужно
    if args.merge_after_training and args.method in ["lora", "qlora"]:
        trainer.merge_and_save()
    
    print("Training completed successfully!")


if __name__ == "__main__":
    main()
