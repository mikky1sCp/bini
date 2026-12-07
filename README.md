# Bini v1

LLM на ~120M параметров, обученная на русском.

## Архитектура

- **Параметры:** ~120M
- **Слои:** 15
- **Размерность:** 768
- **Головы внимания:** 12 (Q) + 4 (K, V) — Grouped-Query Attention
- **FFN:** SwiGLU
- **Нормализация:** RMSNorm (eps=1e-5, variance в fp32) + QK-norm
- **Позиционное кодирование:** RoPE (с кэшем cos/sin)
- **Блок:** Sequential (Attention → FFN), pre-norm

## Особенности

1. **Sequential Attention + FFN** — стандартный стабильный стек (LLaMA/Mistral)
2. **GQA** — 12 Q / 4 KV, экономия KV-cache в 3×
3. **QK-norm** — стабильность в bf16
4. **SwiGLU** — лучшая сходимость
5. **bf16** — смешанное обучение
6. **KV-cache** в инференсе — O(1) на новых токенах
7. **torch.compile** — опционально (`CONFIG["use_compile"]`)

## Данные

- **Pretrain:** `HuggingFaceFW/fineweb-2` (`rus_Cyrl`), русский
- **Токенизатор:** Unigram, 32k, NFC-нормализация
- **SFT:** `d0rj/alpaca-ru` (~47k instruction→response)
- **Чат-токены:** `<|im_start|>`, `<|im_end|>`, `<|user|>`, `<|assistant|>`

## Установка

```bash
pip install -r requirements.txt
```

## Пайплайн

```bash
python prepare_data.py        # стриминг FineWeb-2 (rus) + токенизатор + токенизация
python train.py               # pretrain
python add_chat_tokens.py     # resize эмбеддингов под чат-токены
python sft.py                 # SFT на русском alpaca
python generate.py --prompt "Привет! Расскажи о себе."
```

## Ограничения

- Обучена на русском (FineWeb-2 rus_Cyrl + alpaca-ru). Промпт лучше давать на русском.
- Контекст 2048, разумная генерация — первые 200–500 токенов.
- Для качества выше — замени SFT на `IlyaGusev/saiga_scored` (с фильтром `score >= 0.6`).
```

---

## Как запускать

```bash
python prepare_data.py
python train.py
python add_chat_tokens.py
python sft.py
python generate.py --prompt "Привет! Расскажи о себе."
```