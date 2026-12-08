# Bini v1

Русская LLM на ~119M параметров. Pretrain на FineWeb-2 (rus_Cyrl), SFT на alpaca-ru.

## Архитектура

| Параметр | Значение |
|----------|----------|
| Параметры | ~119M (94M без эмбеддингов) |
| Слои | 15, pre-norm, sequential (Attention → FFN) |
| Dim / FFN | 768 / 2048 (SwiGLU) |
| Attention | GQA: 12 Q / 4 KV, head_dim 64 |
| Нормализация | RMSNorm (variance в fp32) + QK-norm |
| Позиции | RoPE (base 10000, кэш cos/sin) |
| Контекст | 2048 |
| Vocab | 32000 Unigram (+4 чат-токена = 32004) |
| Прочее | weight tying, KV-cache, bf16 autocast |

## Данные

**Pretrain:** `HuggingFaceFW/fineweb-2`, конфиг `rus_Cyrl`, 1M документов (~1B токенов)

**Токенизатор:** Unigram 32k, NFC, Metaspace; `<pad>=0`, `<unk>=1`, `<bos>=2`, `<eos>=3`; EOS после каждого документа

**SFT:** `d0rj/alpaca-ru` (~47k)

**Чат-токены:** `<|im_start|>`, `<|im_end|>`, `<|user|>`, `<|assistant|>`

## Установка

```bash
# RTX 5090 (sm_120) — только cu128-билд
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Пайплайн

```bash
python prepare_data.py        # FineWeb-2 → JSONL → токенизатор → .bin
python train.py               # pretrain
python add_chat_tokens.py     # +4 токена, resize эмбеддингов
python sft.py                 # SFT
python generate.py --prompt "Привет! Расскажи о себе." --stream
python chat.py                # GUI-чат с историей и стримингом
```

## Pretrain (`train.py`)

| Параметр | Значение |
|----------|----------|
| batch_size / grad_accum | 8 / 16 |
| Токенов на шаг оптимизатора | 262 144 |
| LR | 3e-4, cosine до 10%, warmup авто (5%, ≤2000) |
| Weight decay | 0.1, только матрицы (norm/emb без decay) |
| Dropout | 0.0 |
| Эпохи | 1.5 |
| Grad clip | 1.0 |
| Val | хвост файла, 0.5% |

`max_steps` считается автоматически от размера данных, в шагах оптимизатора.

Память: ~16–18 ГБ при `batch_size=8`. Есть запас — поднимай batch и снижай accum, сохраняя произведение 128.

`grad_checkpointing: True` — если нужно больше batch.

`resume: "auto"` — продолжение с последнего чекпоинта.

`use_compile: False` по умолчанию (Blackwell — сначала eager).

Хранятся 3 последних step-чекпоинта + `best` + `final`.

## SFT (`sft.py`)

| Параметр | Значение |
|----------|----------|
| max_len | 512 (динамический паддинг) |
| batch_size / grad_accum | 8 / 4 |
| LR | 1e-5, cosine, warmup 100 |
| Эпохи / dropout | 3 / 0.05 |
| Val | 2%, сохраняется best |

Labels сдвинуты: `logits[:, :-1]` ↔ `labels[:, 1:]`. При переполнении режется промпт, ответ и `<|im_end|>` сохраняются всегда.

Шаблон:
```
<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
{response}<|im_end|>
```

## Генерация

```bash
python generate.py --prompt "..." --temperature 0        # greedy
python generate.py --prompt "..." --temperature 0.7 --top_k 40 --top_p 0.9 --stream
```

Флаги: `--ckpt`, `--tokenizer`, `--max_tokens`, `--temperature`, `--top_k`, `--top_p`, `--rep_penalty`, `--seed`, `--stream`.

Стоп по `<|im_end|>`, `<|im_start|>`, `<eos>`. Длина ограничена контекстом 2048.

## Чат-интерфейс (`chat.py`)

GUI на tkinter (входит в Python, ничего доустанавливать не надо).

```bash
python chat.py --ckpt checkpoints/bini_v1_sft.pt --tokenizer tokenizer/tokenizer_chat.json
```

**Возможности:**
- История диалога с контекстом
- Стриминг ответов токен за токеном
- Кнопка «Новый чат» — очистка истории и окна
- Настройки на лету: слайдер температуры, спинбокс `max_tokens`
- Раскраска ролей: user (синий), assistant (зелёный), system (серый)
- Горячие клавиши: `Enter` — отправить, `Shift+Enter` — новая строка
- Автообрезка длинной истории при переполнении контекста

Генерация идёт в отдельном потоке, UI не блокируется.

## Артефакты

```
data/raw/fineweb_ru.jsonl              # документы
data/processed/fineweb_ru_tokens.bin   # uint16
tokenizer/tokenizer.json               # pretrain
tokenizer/tokenizer_chat.json          # +чат-токены
checkpoints/bini_v1_step_*.pt          # ротация, 3 шт.
checkpoints/bini_v1_best.pt            # лучший val
checkpoints/bini_v1_final.pt
checkpoints/bini_v1_resized.pt         # после add_chat_tokens
checkpoints/bini_v1_sft.pt
checkpoints/bini_v1_sft_best.pt
```

## Проверка запуска

Pretrain loss стартует около `ln(32000) ≈ 10.37` и падает. Мгновенный ноль или NaN — стоп.

В логе печатается пик памяти (GB) и tok/s по шагам оптимизатора.

SFT loss начинается примерно с уровня pretrain-val и снижается медленно.

## Ограничения

- ~1B токенов на 119M параметров ≈ 8 токенов/параметр — модель недообучена (Chinchilla ~20). Для качества выше: 2–4B токенов или модель меньше.
- Только русский язык.
- Контекст 2048, адекватная генерация — 200–500 токенов.
- Альтернативный SFT: `IlyaGusev/saiga_scored` с фильтром `score >= 0.6`.
