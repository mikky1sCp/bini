"""
Bini v1 — pretrain с поддержкой multi-GPU (DDP через torchrun).
Запуск:
  одно GPU:  python train.py
  N GPU:     torchrun --nproc_per_node=N train.py
"""
import os
import re
import time
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from model import BiniV1

SEED = 42


# ========================= DDP helpers =========================

def setup_ddp():
    """Инициализация DDP. Возвращает (rank, world_size, device)."""
    if "RANK" not in os.environ:
        # Одиночный запуск
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 1, device
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        dist.init_process_group("nccl", rank=rank, world_size=world)
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo", rank=rank, world_size=world)
    return rank, world, device


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def unwrap(model):
    """Снимает все обёртки: DDP / compile."""
    m = model
    for _ in range(4):
        if hasattr(m, "_orig_mod"):
            m = m._orig_mod
        elif hasattr(m, "module"):
            m = m.module
        else:
            break
    return m


def raw_state(model):
    return unwrap(model).state_dict()


def barrier():
    if dist.is_initialized():
        dist.barrier()


# ========================= Config =========================

CONFIG = {
    # Модель
    "vocab_size": 32000,
    "dim": 768,
    "n_layers": 15,
    "n_heads": 12,
    "n_kv_heads": 4,
    "max_seq_len": 2048,
    "dropout": 0.0,
    # Обучение
    "batch_size": 8,          # на ОДНУ GPU
    "grad_accum_steps": 16,   # эффективный batch = bs * accum * world
    "learning_rate": 3e-4,
    "min_lr_frac": 0.1,
    "weight_decay": 0.1,
    "warmup_steps": None,     # авто: 5% от max_steps, не больше 2000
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
    "resume": None,           # None | "auto" | путь к .pt
    # Скорость
    "grad_checkpointing": False,
    "use_compile": False,
}


# ========================= Dataset =========================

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
        start = (self.start + idx) * self.stride
        chunk = self.data[start:start + self.stride].astype(np.int64)
        return torch.from_numpy(chunk[:-1]), torch.from_numpy(chunk[1:])


# ========================= LR / utils =========================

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
        if max_batches and i >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        if torch.isfinite(loss):
            total += loss.item()
            n += 1
    # all-reduce: корректное среднее по всем GPU
    t = torch.tensor([total, float(n)], device=device, dtype=torch.float32)
    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    total, n = t[0].item(), int(t[1].item())
    return total / max(1, n)


def ckpt_step(p: Path) -> int:
    m = re.search(r"step_(\d+)", p.name)
    return int(m.group(1)) if m else -1


def save_ckpt(path, model, optimizer, step, best_val, cfg):
    torch.save(
        {
            "step": step,
            "model_state_dict": raw_state(model),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": cfg,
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


# ========================= Main =========================

def train():
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)

    rank, world, device = setup_ddp()
    is_main = (rank == 0)

    if is_main:
        print(f"Device: {device} | world_size={world}")
        if torch.cuda.is_available():
            print(f"torch: {torch.__version__} | cuda: {torch.version.cuda}")
            print(f"GPU {rank}: {torch.cuda.get_device_name(0)}")

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    ckpt_dir = Path(CONFIG["checkpoint_dir"])
    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    barrier()

    # === Данные ===
    train_ds = FastLLMDataset(CONFIG["data_file"], CONFIG["max_seq_len"], "train", CONFIG["val_frac"])
    val_ds = FastLLMDataset(CONFIG["data_file"], CONFIG["max_seq_len"], "val", CONFIG["val_frac"])

    bs = CONFIG["batch_size"]
    accum = CONFIG["grad_accum_steps"]
    seq = CONFIG["max_seq_len"]
    tokens_per_opt_step_gpu = bs * accum * seq
    tokens_per_opt_step = tokens_per_opt_step_gpu * world
    train_tokens = len(train_ds) * seq
    CONFIG["max_steps"] = max(1, int(train_tokens * CONFIG["epochs"] / tokens_per_opt_step))

    if CONFIG["warmup_steps"] is None:
        CONFIG["warmup_steps"] = min(2000, max(50, int(0.05 * CONFIG["max_steps"])))

    if is_main:
        print(f"Train blocks:         {len(train_ds):,}  (~{train_tokens/1e9:.2f}B токенов)")
        print(f"Val blocks:           {len(val_ds):,}")
        print(f"GPU:                  {world}")
        print(f"Токенов/шаг/GPU:      {tokens_per_opt_step_gpu:,}")
        print(f"Токенов/шаг (всего):  {tokens_per_opt_step:,}")
        print(f"Max steps:            {CONFIG['max_steps']:,}  ({CONFIG['epochs']} эпох)")
        print(f"Warmup:               {CONFIG['warmup_steps']:,}")

    train_sampler = DistributedSampler(
        train_ds, num_replicas=world, rank=rank,
        shuffle=True, seed=SEED, drop_last=True,
    )
    val_sampler = DistributedSampler(
        val_ds, num_replicas=world, rank=rank,
        shuffle=False, drop_last=False,
    )

    train_loader = DataLoader(
        train_ds, batch_size=bs, sampler=train_sampler,
        num_workers=4, pin_memory=True, prefetch_factor=4,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs, sampler=val_sampler,
        num_workers=2, pin_memory=True, persistent_workers=True,
    )

    # === Модель ===
    model = BiniV1(
        vocab_size=CONFIG["vocab_size"], dim=CONFIG["dim"], n_layers=CONFIG["n_layers"],
        n_heads=CONFIG["n_heads"], n_kv_heads=CONFIG["n_kv_heads"],
        max_seq_len=CONFIG["max_seq_len"], dropout=CONFIG["dropout"],
    ).to(device)
    model.set_gradient_checkpointing(CONFIG["grad_checkpointing"])

    if is_main:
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
        unwrap(model).load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        opt_step = ck["step"]
        micro_step = opt_step * accum
        best_val = ck.get("best_val", float("inf"))
        if is_main:
            print(f"▶ Resume: {resume} (step {opt_step})")

    # === DDP wrap ===
    if dist.is_initialized():
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[rank] if torch.cuda.is_available() else None,
        )

    if CONFIG["use_compile"]:
        if is_main:
            print("torch.compile(mode='default')...")
        model = torch.compile(model, mode="default")

    if is_main:
        total_tokens = CONFIG["max_steps"] * tokens_per_opt_step
        print(f"\n🚀 Старт. ~{total_tokens / 1e9:.2f}B токенов.\n")

    unwrap(model).train()
    optimizer.zero_grad(set_to_none=True)
    run_loss, run_micro = 0.0, 0
    last_log_step = opt_step
    t_log = time.time()
    done = False

    for epoch in range(1000):
        train_sampler.set_epoch(epoch)   # важно для shuffle в DDP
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

            if is_main and opt_step % CONFIG["log_every"] == 0:
                elapsed = time.time() - t_log
                sps = (opt_step - last_log_step) / max(1e-9, elapsed)
                tps = sps * tokens_per_opt_step       # с учётом всех GPU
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
                star = ""
                if vl < best_val:
                    best_val = vl
                    if is_main:
                        save_ckpt(ckpt_dir / "bini_v1_best.pt",
                                  model, optimizer, opt_step, best_val, CONFIG)
                        star = " ⭐"
                if is_main:
                    print(f"  [VAL] step {opt_step}: {vl:.4f}{star}")
                t_log = time.time()

            if opt_step % CONFIG["save_every"] == 0 and is_main:
                p = ckpt_dir / f"bini_v1_step_{opt_step}.pt"
                save_ckpt(p, model, optimizer, opt_step, best_val, CONFIG)
                rotate_ckpts(ckpt_dir, CONFIG["save_total_limit"])
                print(f"💾 {p}")
                t_log = time.time()

            if opt_step >= CONFIG["max_steps"]:
                done = True
                break
        if done:
            break

    if is_main:
        save_ckpt(ckpt_dir / "bini_v1_final.pt", model, optimizer, opt_step, best_val, CONFIG)
        print(f"\n✅ Обучение завершено: {opt_step} шагов оптимизатора.")
        print(f"Финальный чекпоинт: {ckpt_dir / 'bini_v1_final.pt'}")
        print(f"Best val loss: {best_val:.4f}")

    cleanup_ddp()


if __name__ == "__main__":
    train()