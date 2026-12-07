"""
Bini v1 — pretrain (полный, исправленный)
- opt_step: счётчик идёт по шагам оптимизатора, а не микробатчам
- max_steps считается в тех же единицах (шаги оптимизатора)
- LR-расписание, save/val/log — все привязаны к opt_step
- tokens/sec и ETA корректные (учитывают grad_accum)
- val split с конца данных (0.5%)
- torch.compile отключён по умолчанию (sm_120 / Blackwell — сначала eager)
"""

import os
import time
import math
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, Dataset

from model import BiniV1

SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)

CONFIG = {
    # Модель
    "vocab_size": 32000,
    "dim": 768,
    "n_layers": 15,
    "n_heads": 12,
    "n_kv_heads": 4,
    "max_seq_len": 2048,
    "dropout": 0.1,

    # Обучение
    "batch_size": 32,
    "grad_accum_steps": 4,
    "learning_rate": 3e-4,
    "weight_decay": 0.1,
    "warmup_steps": 2000,
    "epochs": 1.5,          # max_steps посчитается отсюда ниже
    "max_steps": None,      # автопересчёт по размеру данных

    # Данные
    "data_file": "data/processed/fineweb_ru_tokens.bin",
    "tokenizer_file": "tokenizer/tokenizer.json",

    # Сохранение / логи
    "checkpoint_dir": "checkpoints",
    "save_every": 500,
    "log_every": 50,
    "val_every": 500,
    "val_frac": 0.005,

    # Скорость
    "use_compile": False,   # включи после успешного первого прогона
}


class FastLLMDataset(Dataset):
    """memmap-датасет с train/val split по блокам (val — с конца файла)."""

    def __init__(self, bin_file: str, block_size: int,
                 split: str = "train", val_frac: float = 0.005):
        self.block_size = block_size
        self.data = np.memmap(bin_file, dtype=np.uint16, mode="r")
        total_blocks = len(self.data) // (block_size + 1)
        n_val = max(1, int(total_blocks * val_frac))
        if split == "train":
            self.start = 0
            self.end = total_blocks - n_val
        else:
            self.start = total_blocks - n_val
            self.end = total_blocks

    def __len__(self):
        return self.end - self.start

    def __getitem__(self, idx):
        block = self.start + idx
        start = block * self.block_size
        end = start + self.block_size + 1
        chunk = self.data[start:end].astype(np.int64)
        return torch.from_numpy(chunk[:-1]), torch.from_numpy(chunk[1:])


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float) -> float:
    """Cosine decay с warmup. step — шаг оптимизатора."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    decay_ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return max_lr * (0.1 + 0.9 * coeff)


@torch.no_grad()
def validate(model, val_loader, device, max_batches: int = 20) -> float:
    model.eval()
    total_loss = 0.0
    n = 0
    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), y.view(-1)
            )
        total_loss += loss.item()
        n += 1
    model.train()
    return total_loss / max(1, n)


def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "Нужна CUDA. Проверь torch cu128 под 5090."
    print(f"Device: {device} | {torch.cuda.get_device_name(0)}")
    print(f"torch: {torch.__version__} | cuda: {torch.version.cuda}")
    torch.backends.cudnn.benchmark = True

    # === Авто-пересчёт max_steps (шаги оптимизатора) ===
    data_size = os.path.getsize(CONFIG["data_file"]) // 2  # uint16
    tokens_per_opt_step = (
        CONFIG["batch_size"] * CONFIG["grad_accum_steps"] * CONFIG["max_seq_len"]
    )
    CONFIG["max_steps"] = max(1, int(data_size * CONFIG["epochs"] / tokens_per_opt_step))
    print(f"Токенов в файле:      {data_size:,}")
    print(f"Токенов/шаг оптим.:   {tokens_per_opt_step:,}")
    print(f"Max steps:            {CONFIG['max_steps']:,}  ({CONFIG['epochs']} эпох)")

    # === Модель ===
    model = BiniV1(
        vocab_size=CONFIG["vocab_size"],
        dim=CONFIG["dim"],
        n_layers=CONFIG["n_layers"],
        n_heads=CONFIG["n_heads"],
        n_kv_heads=CONFIG["n_kv_heads"],
        max_seq_len=CONFIG["max_seq_len"],
        dropout=CONFIG["dropout"],
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Параметров:           {n_params/1e6:.1f}M")

    if CONFIG["use_compile"]:
        print("torch.compile(mode='default')...")
        model = torch.compile(model, mode="default")

    # === Оптимизатор ===
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
        betas=(0.9, 0.95),
    )

    # === Данные ===
    train_ds = FastLLMDataset(
        CONFIG["data_file"], CONFIG["max_seq_len"], "train", CONFIG["val_frac"]
    )
    val_ds = FastLLMDataset(
        CONFIG["data_file"], CONFIG["max_seq_len"], "val", CONFIG["val_frac"]
    )
    print(f"Train blocks:         {len(train_ds):,}")
    print(f"Val blocks:           {len(val_ds):,}")

    train_loader = DataLoader(
        train_ds,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2,
        drop_last=True,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        drop_last=False,
    )

    Path(CONFIG["checkpoint_dir"]).mkdir(exist_ok=True)

    # === Тренировочный цикл ===
    print(f"\n🚀 Старт. ~{CONFIG['max_steps'] * tokens_per_opt_step / 1e9:.2f}B токенов.\n")
    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    loss_count = 0
    start_time = time.time()

    opt_step = 0     # шаг оптимизатора — по нему считаем max_steps, LR, save, val
    micro_step = 0   # микробатч — по нему накапливаем градиент
    best_val = float("inf")

    for epoch in range(100):
        for x, y in train_loader:
            if opt_step >= CONFIG["max_steps"]:
                break

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(
                    logits.view(-1, logits.size(-1)), y.view(-1)
                )

            loss = loss / CONFIG["grad_accum_steps"]
            loss.backward()

            total_loss += loss.item() * CONFIG["grad_accum_steps"]
            loss_count += 1
            micro_step += 1

            # Шаг оптимизатора — только когда накоплен полный батч
            if micro_step % CONFIG["grad_accum_steps"] == 0:
                lr = get_lr(
                    opt_step, CONFIG["warmup_steps"],
                    CONFIG["max_steps"], CONFIG["learning_rate"],
                )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                # Логирование
                if opt_step % CONFIG["log_every"] == 0:
                    avg_loss = total_loss / loss_count
                    elapsed = time.time() - start_time
                    opt_steps_per_sec = loss_count / elapsed
                    tps = opt_steps_per_sec * tokens_per_opt_step
                    eta_h = (CONFIG["max_steps"] - opt_step) / opt_steps_per_sec / 3600
                    print(
                        f"Step {opt_step:6d}/{CONFIG['max_steps']} | "
                        f"Loss {avg_loss:.4f} | LR {lr:.2e} | "
                        f"{tps:.0f} tok/s | ETA {eta_h:.1f}h"
                    )
                    total_loss = 0.0
                    loss_count = 0
                    start_time = time.time()

                # Валидация
                if opt_step % CONFIG["val_every"] == 0:
                    val_loss = validate(model, val_loader, device)
                    marker = " ⭐" if val_loss < best_val else ""
                    print(f"  [VAL] step {opt_step}: {val_loss:.4f}{marker}")
                    if val_loss < best_val:
                        best_val = val_loss

                # Чекпоинт
                if opt_step % CONFIG["save_every"] == 0:
                    ckpt = Path(CONFIG["checkpoint_dir"]) / f"bini_v1_step_{opt_step}.pt"
                    state = (
                        model._orig_mod.state_dict()
                        if hasattr(model, "_orig_mod")
                        else model.state_dict()
                    )
                    torch.save(
                        {
                            "step": opt_step,
                            "model_state_dict": state,
                            "optimizer_state_dict": optimizer.state_dict(),
                            "config": CONFIG,
                        },
                        ckpt,
                    )
                    print(f"💾 {ckpt}")

        if opt_step >= CONFIG["max_steps"]:
            break

    # === Финальный чекпоинт ===
    final = Path(CONFIG["checkpoint_dir"]) / "bini_v1_final.pt"
    state = (
        model._orig_mod.state_dict()
        if hasattr(model, "_orig_mod")
        else model.state_dict()
    )
    torch.save(
        {
            "step": opt_step,
            "model_state_dict": state,
            "optimizer_state_dict": optimizer.state_dict(),
            "config": CONFIG,
        },
        final,
    )
    print(f"\n✅ Обучение завершено. {opt_step} шагов оптимизатора.")
    print(f"Финальный чекпоинт: {final}")
    print(f"Best val loss: {best_val:.4f}")


if __name__ == "__main__":
    train()