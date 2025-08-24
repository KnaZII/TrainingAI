# 🚀 Универсальный скрипт для дообучения языковых моделей

Простой и мощный инструмент для дообучения любых языковых моделей с поддержкой различных методов обучения (Full Fine-tuning, LoRA, QLoRA).

## 📋 Возможности

- ✅ Поддержка любых моделей из HuggingFace
- ✅ Три метода обучения: Full, LoRA, QLoRA
- ✅ Три типа датасетов: instruction, chat, completion
- ✅ Автоматическая оптимизация под доступную память
- ✅ Поддержка квантизации для слабых GPU
- ✅ Возобновление обучения с чекпоинта
- ✅ Детальное логирование процесса

## 🛠 Установка

### Для NVIDIA GPU:
```bash
# Установка зависимостей
pip install -r requirements.txt

# Для поддержки квантизации (опционально)
pip install bitsandbytes

# Для Flash Attention 2 (опционально, ускоряет обучение)
pip install flash-attn --no-build-isolation
```

### Для AMD GPU (DirectML):
```bash
# Запустите установочный скрипт
install_directml.bat

# Или установите вручную:
pip install torch-directml
pip install -r requirements_directml.txt
```

## 📁 Структура проекта

```
.
├── train_model.py          # Основной скрипт обучения
├── config.yaml            # Файл конфигурации
├── requirements.txt       # Зависимости
├── datasets/             # Примеры датасетов
│   ├── instruction_dataset.json  # Датасет инструкций
│   ├── chat_dataset.json        # Датасет диалогов
│   └── completion_dataset.json  # Датасет для дополнения текста
└── outputs/              # Результаты обучения (создается автоматически)
```

## 🚀 Быстрый старт

### 1. Базовое обучение с LoRA (использует локальную модель)

```bash
python train_model.py \
  --dataset_path datasets/instruction_dataset.json \
  --dataset_type instruction \
  --method lora \
  --num_epochs 3 \
  --batch_size 4 \
  --learning_rate 2e-4
```

**Примечание:** Скрипт автоматически использует локальную модель из папки `deepseek-coder-1.3b-instruct`, поэтому скачивание не требуется!

### 2. Обучение на слабом GPU (< 8GB VRAM)

```bash
python train_model.py \
  --dataset_path datasets/instruction_dataset.json \
  --dataset_type instruction \
  --method qlora \
  --batch_size 1 \
  --gradient_accumulation_steps 16 \
  --max_length 512 \
  --fp16
```

### 3. Обучение на chat данных

```bash
python train_model.py \
  --dataset_path datasets/chat_dataset.json \
  --dataset_type chat \
  --method lora \
  --num_epochs 3
```

### 4. Использование другой модели из HuggingFace

```bash
python train_model.py \
  --model_name "microsoft/phi-2" \
  --model_path "" \
  --dataset_path datasets/instruction_dataset.json \
  --method lora
```

### 5. Использование локальной модели из другой папки

```bash
python train_model.py \
  --model_path "/path/to/your/model" \
  --dataset_path datasets/instruction_dataset.json \
  --method lora
```

### 6. Обучение на AMD GPU (DirectML) - для RX5700XT и других AMD карт

```bash
# Быстрое обучение на AMD GPU
python train_directml.py \
  --dataset_path datasets/instruction_dataset.json \
  --dataset_type instruction \
  --method lora \
  --num_epochs 2 \
  --batch_size 2 \
  --max_length 256

# Для более мощных AMD GPU можно увеличить параметры:
python train_directml.py \
  --dataset_path datasets/instruction_dataset.json \
  --batch_size 4 \
  --max_length 512 \
  --gradient_accumulation_steps 4
```

## 📊 Форматы датасетов

### Instruction Format
```json
[
  {
    "instruction": "Напиши функцию для сортировки",
    "input": "список: [3, 1, 2]",
    "output": "def sort_list(lst):\n    return sorted(lst)"
  }
]
```

### Chat Format
```json
[
  {
    "messages": [
      {"role": "user", "content": "Как работает Python?"},
      {"role": "assistant", "content": "Python - это интерпретируемый язык..."}
    ]
  }
]
```

### Completion Format
```json
[
  {
    "text": "Полный текст для обучения модели..."
  }
]
```

## ⚙️ Параметры обучения

### Основные параметры

| Параметр | Описание | По умолчанию |
|----------|----------|--------------|
| `--dataset_path` | Путь к датасету | Обязательный |
| `--dataset_type` | Тип датасета (instruction/chat/completion) | instruction |
| `--method` | Метод обучения (full/lora/qlora) | lora |
| `--model_name` | Модель из HuggingFace | deepseek-ai/deepseek-coder-1.3b-instruct |
| `--output_dir` | Директория для сохранения | outputs |

### Гиперпараметры обучения

| Параметр | Описание | По умолчанию |
|----------|----------|--------------|
| `--num_epochs` | Количество эпох | 3 |
| `--batch_size` | Размер батча | 4 |
| `--learning_rate` | Скорость обучения | 2e-4 |
| `--gradient_accumulation_steps` | Накопление градиентов | 4 |
| `--max_length` | Максимальная длина текста | 2048 |

### Параметры LoRA

| Параметр | Описание | По умолчанию |
|----------|----------|--------------|
| `--lora_r` | Ранг LoRA | 16 |
| `--lora_alpha` | Альфа LoRA | 32 |
| `--lora_dropout` | Dropout для LoRA | 0.1 |

### Оптимизация

| Параметр | Описание | По умолчанию |
|----------|----------|--------------|
| `--fp16` | Использовать FP16 | False |
| `--bf16` | Использовать BF16 | False |
| `--gradient_checkpointing` | Экономия памяти | True |

## 💡 Советы по обучению

### Выбор метода обучения

- **Full Fine-tuning**: Лучшее качество, но требует много памяти (>24GB VRAM)
- **LoRA**: Хороший баланс качества и ресурсов (8-16GB VRAM)
- **QLoRA**: Для слабых GPU, экономит память (<8GB VRAM)

### Оптимизация под вашу GPU

**Слабая GPU (< 8GB VRAM):**
```bash
--method qlora --batch_size 1 --gradient_accumulation_steps 16 --max_length 512
```

**Средняя GPU (8-16GB VRAM):**
```bash
--method lora --batch_size 2 --gradient_accumulation_steps 8 --max_length 1024
```

**Мощная GPU (> 16GB VRAM):**
```bash
--method lora --batch_size 4 --gradient_accumulation_steps 4 --max_length 2048
```

**AMD GPU (DirectML) - RX5700XT и подобные:**
```bash
python train_directml.py --batch_size 2 --gradient_accumulation_steps 8 --max_length 256 --learning_rate 1e-4
```

### Решение проблем

**Out of Memory (OOM):**
- Уменьшите `batch_size`
- Увеличьте `gradient_accumulation_steps`
- Уменьшите `max_length`
- Используйте `--method qlora`
- Включите `--gradient_checkpointing`

**Медленное обучение:**
- Используйте `--fp16` или `--bf16`
- Уменьшите `logging_steps`
- Установите Flash Attention 2

**Плохое качество:**
- Увеличьте `num_epochs`
- Подберите `learning_rate` (попробуйте 1e-4, 5e-5)
- Увеличьте размер датасета
- Используйте `--method full` если хватает памяти

## 📈 Мониторинг обучения

Логи сохраняются в `outputs/YYYYMMDD_HHMMSS/logs/`. Для визуализации используйте TensorBoard:

```bash
tensorboard --logdir outputs/
```

## 🔄 Продолжение обучения

Чтобы продолжить прерванное обучение:

```bash
python train_model.py \
  --dataset_path datasets/instruction_dataset.json \
  --resume_from_checkpoint outputs/20240101_120000/checkpoint-500
```

## 🤝 Слияние LoRA с базовой моделью

После обучения LoRA можно слить веса с базовой моделью:

```bash
python train_model.py \
  --dataset_path datasets/instruction_dataset.json \
  --method lora \
  --merge_after_training
```

## 📝 Создание собственного датасета

1. Выберите формат (instruction/chat/completion)
2. Создайте JSON файл по примеру из `datasets/`
3. Минимум 100 примеров для хорошего результата
4. Разнообразие важнее количества

## 🔧 Требования

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.7+ (для GPU)
- Минимум 8GB RAM
- Минимум 4GB VRAM (для GPU)

## 📦 Зависимости

```txt
torch>=2.0.0
transformers>=4.35.0
accelerate>=0.24.0
peft>=0.6.0
datasets>=2.14.0
bitsandbytes>=0.41.0  # Для квантизации
tensorboard>=2.14.0
tqdm>=4.66.0
```

## ❓ FAQ

**Q: Какую модель выбрать для начала?**
A: Рекомендуем начать с небольших моделей (1-3B параметров) типа DeepSeek-Coder-1.3B или Phi-2.

**Q: Сколько данных нужно для обучения?**
A: Минимум 100 примеров, оптимально 1000-10000 для хорошего качества.

**Q: Можно ли обучать на CPU?**
A: Да, но очень медленно. Используйте `--method lora --batch_size 1 --max_length 256`.

**Q: Как использовать обученную модель?**
A: Модель сохраняется в `outputs/*/final_model/`. Загрузите её через transformers:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("outputs/20240101_120000/final_model")
tokenizer = AutoTokenizer.from_pretrained("outputs/20240101_120000/final_model")
```

## 📄 Лицензия

MIT License - используйте свободно!

## 🙏 Благодарности

Спасибо сообществу HuggingFace за отличные инструменты!
#   T r a i n i n g A I  
 