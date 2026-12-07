"""
Подготовка данных для Bini v1 (русский)
"""
import os
import numpy as np
from pathlib import Path
from tqdm import tqdm
from tokenizers import Tokenizer
from tokenizers.models import Unigram
from tokenizers.trainers import UnigramTrainer
from tokenizers.pre_tokenizers import Metaspace
from tokenizers.normalizers import NFC
from datasets import load_dataset

VOCAB_SIZE = 32000
DATASET_NAME = "HuggingFaceFW/fineweb-2"   # ← FIX: было fineweb (english-only)
DATASET_CONFIG = "rus_Cyrl"
MAX_SAMPLES = 1_000_000


def download_and_prepare_data(output_dir: str = "data/raw"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"Загрузка {DATASET_NAME} ({DATASET_CONFIG})...")
    dataset = load_dataset(DATASET_NAME, name=DATASET_CONFIG, split="train", streaming=True)
    output_file = Path(output_dir) / "fineweb_ru.txt"
    with open(output_file, "w", encoding="utf-8") as f:
        for i, sample in enumerate(tqdm(dataset, total=MAX_SAMPLES, desc="Загрузка")):
            if i >= MAX_SAMPLES:
                break
            f.write(sample["text"] + "\n\n")
    print(f"Сохранено {MAX_SAMPLES} текстов в {output_file}")
    return output_file


def train_tokenizer(text_file: str, output_dir: str = "tokenizer"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print("Обучение Unigram-токенизатора...")
    tokenizer = Tokenizer(Unigram())
    tokenizer.normalizer = NFC()            # ← FIX: нормализация для кириллицы
    tokenizer.pre_tokenizer = Metaspace()
    trainer = UnigramTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
        limit_alphabet=1000,
    )
    tokenizer.train([text_file], trainer)
    tokenizer_path = Path(output_dir) / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    print(f"Токенизатор сохранён: {tokenizer_path}, vocab={tokenizer.get_vocab_size()}")
    return tokenizer


def tokenize_and_save(text_file: str, tokenizer: Tokenizer, output_dir: str = "data/processed"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    output_file = Path(output_dir) / "fineweb_ru_tokens.bin"
    BATCH = 1000
    print("Токенизация батчами по строкам...")
    with open(text_file, "r", encoding="utf-8") as fin, open(output_file, "wb") as fout:
        batch = []
        for line in tqdm(fin, desc="Токенизация"):
            batch.append(line)
            if len(batch) >= BATCH:
                for enc in tokenizer.encode_batch(batch):
                    np.array(enc.ids, dtype=np.uint16).tofile(fout)
                batch = []
        if batch:
            for enc in tokenizer.encode_batch(batch):
                np.array(enc.ids, dtype=np.uint16).tofile(fout)
    file_size = output_file.stat().st_size
    num_tokens = file_size // 2
    print(f"Сохранено {num_tokens:,} токенов ({file_size / 1024**3:.2f} GB)")
    return output_file


if __name__ == "__main__":
    text_file = download_and_prepare_data()
    tokenizer = train_tokenizer(text_file)
    bin_file = tokenize_and_save(text_file, tokenizer)
    print("\n✅ Данные готовы.")
    print(f"Токенизатор: tokenizer/tokenizer.json")
    print(f"Данные: {bin_file}")