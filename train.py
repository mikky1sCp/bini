"""
Bini v1 — pretrain.
Шаги оптимизатора everywhere; tok/s и ETA корректные; авто-warmup;
train/val без перекрытия; param-groups; resume; ротация чекпоинтов; best-ckpt.
"""
import re
import time
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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
    "dropout": 0.0,          # претрейн на большом корпусе — без dropout
    # Обучение
    "batch_size": 8,         # 32 не влезает в 32 ГБ (логиты + fp32 CE)
    "grad_accum_steps": 16,  # 8*16*2048 = 262k токенов/шаг
    "learning_rate": 3e-4,
    "min_lr_frac": 0.1,
    "weight_decay": 0.1,
    "warmup_steps": None,    # авто: 5% от max_steps, не больше 2000
    "epochs": 1.5,
    "max_steps": None,
    "grad_clip": 1.0,
    # Данные / сохранение
    "data_file": "data/processed/fineweb_ru_tokens.bin",
    "checkpoint_dir": "checkpoints",
    "save_every": 500,
    "log_every": 50,
    "val_every": 500,
    "val_batches": 50,
    "val_frac": 0.005,
    "save_total_limit": 3,
    "resume": None,          # None | "auto" | путь к .pt
    # Скорость
    "grad_checkpointing": False,   # True -> можно поднять batch_size
    "use_compile": False,
}


class FastLLMDataset(Dataset):
    """memmap, блоки по (block_size+1) токенов, val — хвост файла, без перекрытия."""

    def __init__(self, bin_file, block_size, split="train", val_frac=0.005):
        self.block_size = block_size
        self.stride = block_size + 1
        self.data = np.memmap(bin_file, dtype=np.uint16, mode="r")
        total_blocks = len(self.data) // self.stride
        assert total_blocks >= 2, "Слишком мало данных"
        n_val = max(1, int(total_blocks * val_frac))
        if split == "train":
            self.start, self.end = 0, total_blocks - n_val
        else:
            self.start, self.end = total_blocks - n_val, total_blocks

    def __len__(self):
        return self.end - self.start

    def __getitem__(self, idx):
        start = (self.start + idx) * self.stride      # ← шаг = block_size+1
        chunk = self.data[start:start + self.stride].astype(np.int64)
        return torch.from_numpy(chunk[:-1]), torch.from_numpy(chunk[1:])


def get_lr(step, warmup, max_steps, max_lr, min_frac=0.1):
    if step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    ratio = (step - warmup) / max(1, max_steps - warmup)
    ratio = min(1.0, max(0.0, ratio))
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return max_lr * (min_frac + (1.0 - min_frac) * coeff)


@torch.no_grad()
def validate(model, val_loader, device, max_batches=50):
    model.eval()
    total, n = 0.0, 0
    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        total += loss.item()
        n += 1
    model.train()
    return total / max(1, n)


def ckpt_step(p: Path) -> int:
    m = re.search(r"step_(\d+)", p.name)
    return int(m.group(1)) if m else -1


def raw_state(model):
    m = getattr(model, "_orig_mod", model)
    return m.state_dict()


def save_ckpt(path, model, optimizer, step, best_val):
    torch.save(
        {
            "step": step,
            "model_state_dict": raw_state(model),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": CONFIG,
            "best_val": best_val,
        },
        path,
    )


def rotate_ckpts(dirpath: Path, limit: int):
    if limit <= 0:
        return
    cands = sorted(dirpath.glob("bini_v1_step_*.pt"), key=ckpt_step)
    for p in cands[:-limit]:
        p.unlink(missing_ok=True)


def train():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "Нужна CUDA. Проверь torch cu128 под 5090."
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    print(f"Device: {device} | {torch.cuda.get_device_name(0)}")
    print(f"torch: {torch.__version__} | cuda: {torch.version.cuda}")

    ckpt_dir = Path(CONFIG["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # === Данные ===
    train_ds = FastLLMDataset(CONFIG["data_file"], CONFIG["max_seq_len"], "train", CONFIG["val_frac"])
    val_ds = FastLLMDataset(CONFIG["data_file"], CONFIG["max_seq_len"], "val", CONFIG["val_frac"])
    bs, accum, seq = CONFIG["batch_size"], CONFIG["grad_accum_steps"], CONFIG["max_seq_len"]
    tokens_per_opt_step = bs * accum * seq
    train_tokens = len(train_ds) * seq
    CONFIG["max_steps"] = max(1, int(train_tokens * CONFIG["epochs"] / tokens_per_opt_step))
    if CONFIG["warmup_steps"] is None:
        CONFIG["warmup_steps"] = min(2000, max(50, int(0.05 * CONFIG["max_steps"])))

    print(f"Train blocks:         {len(train_ds):,}  (~{train_tokens/1e9:.2f}B токенов)")
    print(f"Val blocks:           {len(val_ds):,}")
    print(f"Токенов/шаг оптим.:   {tokens_per_opt_step:,}")
    print(f"Max steps:            {CONFIG['max_steps']:,}  ({CONFIG['epochs']} эпох)")
    print(f"Warmup:               {CONFIG['warmup_steps']:,}")

    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True, num_workers=4, pin_memory=True,
        prefetch_factor=4, drop_last=True, persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs, shuffle=False, num_workers=2, pin_memory=True,
        drop_last=False, persistent_workers=True,
    )

    # === Модель ===
    model = BiniV1(
        vocab_size=CONFIG["vocab_size"], dim=CONFIG["dim"], n_layers=CONFIG["n_layers"],
        n_heads=CONFIG["n_heads"], n_kv_heads=CONFIG["n_kv_heads"],
        max_seq_len=CONFIG["max_seq_len"], dropout=CONFIG["dropout"],
    ).to(device)
    model.set_gradient_checkpointing(CONFIG["grad_checkpointing"])
    print(f"Параметров:           {model.num_params()/1e6:.1f}M "
          f"(без эмбеддингов {model.num_params(True)/1e6:.1f}M)")

    optimizer = model.configure_optimizers(
        CONFIG["learning_rate"], CONFIG["weight_decay"], betas=(0.9, 0.95)
    )

    # === Resume ===
    opt_step, micro_step, best_val = 0, 0, float("inf")
    resume = CONFIG["resume"]
    if resume == "auto":
        cands = sorted(ckpt_dir.glob("bini_v1_step_*.pt"), key=ckpt_step)
        resume = str(cands[-1]) if cands else None
    if resume:
        ck = torch.load(resume, map_location=device, weights_only=True)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        opt_step = ck["step"]
        micro_step = opt_step * accum
        best_val = ck.get("best_val", float("inf"))
        print(f"▶ Resume: {resume} (step {opt_step})")

    if CONFIG["use_compile"]:
        print("torch.compile(mode='default')...")
        model = torch.compile(model, mode="default")

    print(f"\n🚀 Старт. ~{CONFIG['max_steps'] * tokens_per_opt_step / 1e9:.2f}B токенов.\n")
    model.train()
    optimizer.zero_grad(set_to_none=True)

    run_loss, run_micro = 0.0, 0
    last_log_step = opt_step
    t_log = time.time()
    done = False

    for epoch in range(1000):
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            (loss / accum).backward()

            run_loss += loss.item()
            run_micro += 1
            micro_step += 1
            if micro_step % accum != 0:
                continue

            lr = get_lr(opt_step, CONFIG["warmup_steps"], CONFIG["max_steps"],
                        CONFIG["learning_rate"], CONFIG["min_lr_frac"])
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            if opt_step % CONFIG["log_every"] == 0:
                elapsed = time.time() - t_log
                sps = (opt_step - last_log_step) / max(1e-9, elapsed)   # шАГИ ОПТИМИЗАТОРА
                tps = sps * tokens_per_opt_step
                eta_h = (CONFIG["max_steps"] - opt_step) / max(1e-9, sps) / 3600
                mem = torch.cuda.max_memory_allocated() / 1024 ** 3
                print(f"Step {opt_step:6d}/{CONFIG['max_steps']} | "
                      f"Loss {run_loss / max(1, run_micro):.4f} | LR {lr:.2e} | "
                      f"{tps:.0f} tok/s | ETA {eta_h:.1f}h | {mem:.1f}GB")
                run_loss, run_micro = 0.0, 0
                last_log_step = opt_step
                t_log = time.time()

            if opt_step % CONFIG["val_every"] == 0:
                vl = validate(model, val_loader, device, CONFIG["val_batches"])
                star = " ⭐" if vl < best_val else ""
                print(f"  [VAL] step {opt_step}: {vl:.4f}{star}")
                if vl < best_val:
                    best_val = vl
                    save_ckpt(ckpt_dir / "bini_v1_best.pt", model, optimizer, opt_step, best_val)
                t_log = time.time()   # валидация не должна портить tok/s

            if opt_step % CONFIG["save_every"] == 0:
                p = ckpt_dir / f"bini_v1_step_{opt_step}.pt"
                save_ckpt(p, model, optimizer, opt_step, best_val)
                rotate_ckpts(ckpt_dir, CONFIG["save_total_limit"])
                print(f"💾 {p}")
                t_log = time.time()

            if opt_step >= CONFIG["max_steps"]:
                done = True
                break
        if done:
            break

    save_ckpt(ckpt_dir / "bini_v1_final.pt", model, optimizer, opt_step, best_val)
    print(f"\n✅ Обучение завершено: {opt_step} шагов оптимизатора.")
    print(f"Финальный чекпоинт: {ckpt_dir / 'bini_v1_final.pt'}")
    print(f"Best val loss: {best_val:.4f}")


if __name__ == "__main__":
    train()