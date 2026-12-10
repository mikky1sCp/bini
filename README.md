# NanoLLM - 10M Parameter Multi-Task Model

Маленькая, но мощная модель для рассуждений, чата и общения на русском языке.

## 🚀 Быстрый старт

### Установка
```bash
pip install -r requirements.txt
```

### Подготовка данных
```bash
python scripts/prepare_data.py
```

### Обучение
```bash
python scripts/train.py
```

### Инференс
```bash
python inference/chat.py
```

## 📊 Возможности

- ✅ Математические рассуждения
- ✅ Русский язык
- ✅ Чат-бот
- ✅ Приятное общение

## 🏗️ Архитектура

- 10M параметров
- GQA (Grouped Query Attention)
- RoPE positional embeddings
- SwiGLU activation
- RMSNorm
- Flash Attention 2

## 💻 Требования

- GPU: T4 (16GB) или лучше
- RAM: 16GB+
- Python 3.8+