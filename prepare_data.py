"""
Подготовка данных для Bini v1 (русский).
Изменения:
  * raw хранится как JSONL (границы документов не теряются)
  * токенизатор: unk_id=1 (<unk>, а не <pad>), limit_alphabet=4000
  * токенизация по ДОКУМЕНТАМ, после каждого — <|eos|>
  * токенизатор обучается на срезе текста (быстро, мало RAM)
"""
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import Unigram
from tokenizers.trainers import UnigramTrainer
from tokenizers.pre_tokenizers import Metaspace
from tokenizers.normalizers import NFC

VOCAB_SIZE = 32000
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3

DATASET_NAME = "HuggingFaceFW/fineweb-2"
DATASET_CONFIG = "rus_Cyrl"
MAX_SAMPLES = 1_000_000

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
TOK_DIR = Path("tokenizer")
JSONL_FILE = RAW_DIR / "fineweb_ru.jsonl"
TOK_TRAIN_TXT = RAW_DIR / "tokenizer_train.txt"
BIN_FILE = PROC_DIR / "fineweb_ru_tokens.bin"

TOK_TRAIN_BYTES = 512 * 1024 ** 2   # срез для обучения токенизатора


def download_raw():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Загрузка {DATASET_NAME} ({DATASET_CONFIG})...")
    ds = load_dataset(DATASET_NAME, name=DATASET_CONFIG, split="train", streaming=True)
    n = 0
    with open(JSONL_FILE, "w", encoding="utf-8") as f:
        for sample in tqdm(ds, total=MAX_SAMPLES, desc="Загрузка"):
            if n >= MAX_SAMPLES:
                break
            text = (sample.get("text") or "").strip()
            if len(text) < 64:
                continue
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            n += 1
    print(f"Сохранено {n:,} документов -> {JSONL_FILE}")
    return JSONL_FILE


def train_tokenizer(jsonl_file: Path):
    TOK_DIR.mkdir(parents=True, exist_ok=True)

    written = 0
    with open(jsonl_file, "r", encoding="utf-8") as fin, \
         open(TOK_TRAIN_TXT, "w", encoding="utf-8") as fout:
        for line in fin:
            if written >= TOK_TRAIN_BYTES:
                break
            text = json.loads(line)["text"]
            fout.write(text + "\n\n")
            written += len(text.encode("utf-8"))
    print(f"Срез для токенизатора: {written / 1024**2:.0f} MB")

    tokenizer = Tokenizer(Unigram())
    tokenizer.normalizer = NFC()
    tokenizer.pre_tokenizer = Metaspace(replacement="▁", prepend_scheme="always")

    trainer = UnigramTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,
        unk_token="<unk>",
        unk_id=UNK_ID,            # ← иначе unk_id=0 = <pad>
        limit_alphabet=4000,      # кириллица + латиница + Metaspace-префиксы
        max_piece_length=16,
        n_sub_iterations=2,
        show_progress=True,
    )
    print("Обучение Unigram-токенизатора...")
    tokenizer.train([str(TOK_TRAIN_TXT)], trainer)

    assert tokenizer.token_to_id("<unk>") == UNK_ID
    assert tokenizer.token_to_id("<eos>") == EOS_ID
    assert tokenizer.get_vocab_size() < 65536, "uint16 переполнится"

    path = TOK_DIR / "tokenizer.json"
    tokenizer.save(str(path))
    print(f"Токенизатор: {path}, vocab={tokenizer.get_vocab_size()}")
    print("sanity:", tokenizer.encode("Привет, мир! Это проверка токенизатора.").tokens[:12])
    return tokenizer


def tokenize_and_save(jsonl_file: Path, tokenizer: Tokenizer):
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    BATCH = 512
    total = 0
    buf, docs = [], []

    def flush(fout):
        nonlocal total, buf, docs
        if not docs:
            return
        for enc in tokenizer.encode_batch(docs):
            buf.extend(enc.ids)
            buf.append(EOS_ID)          # ← граница документа
        arr = np.asarray(buf, dtype=np.uint16)
        arr.tofile(fout)
        total += arr.size
        buf, docs = [], []

    with open(jsonl_file, "r", encoding="utf-8") as fin, open(BIN_FILE, "wb") as fout:
        for line in tqdm(fin, desc="Токенизация"):
            docs.append(json.loads(line)["text"])
            if len(docs) >= BATCH:
                flush(fout)
        flush(fout)

    size = BIN_FILE.stat().st_size
    print(f"Сохранено {total:,} токенов ({size / 1024**3:.2f} GB) -> {BIN_FILE}")
    return BIN_FILE


if __name__ == "__main__":
    jsonl = download_raw()
    tok = train_tokenizer(jsonl)
    binf = tokenize_and_save(jsonl, tok)
    print("\n✅ Данные готовы.")
    print(f"Токенизатор: {TOK_DIR / 'tokenizer.json'}")
    print(f"Данные:      {binf}")