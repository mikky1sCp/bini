"""
SFT для Bini v1 — d0rj/alpaca-ru.
Ключевые фиксы:
  * СДВИГ labels: logits[:, :-1] против labels[:, 1:]
  * режется промпт (с хвоста), ответ и <|im_end|> сохраняются всегда
  * динамический паддинг вместо паддинга до 512
  * val-сплит + best-чекпоинт, корректный флеш градиентов
"""
import math
from functools import partial

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from datasets import load_dataset
from tqdm import tqdm

from model import BiniV1

MAX_LEN = 512
BATCH_SIZE = 8
GRAD_ACCUM = 4
LR = 1e-5
EPOCHS = 3
VAL_FRAC = 0.02
DROPOUT = 0.05
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_prompt(instruction, context):
    return (
        f"<|im_start|>user\n{instruction}"
        f"{('\n' + context) if context else ''}"
        f"<|im_end|>\n<|im_start|>assistant\n"
    )


def norm_row(r):
    return {
        "instruction": (r.get("instruction") or r.get("prompt") or "").strip(),
        "context": (r.get("input") or r.get("context") or "").strip(),
        "response": (r.get("output") or r.get("response") or "").strip(),
    }


class SFTDataset(Dataset):
    def __init__(self, rows, tokenizer, max_len=MAX_LEN):
        self.pad_id = tokenizer.token_to_id("<pad>")
        im_end_id = tokenizer.token_to_id("<|im_end|>")
        assert self.pad_id is not None and im_end_id is not None

        prompts, responses = [], []
        for r in rows:
            prompts.append(build_prompt(r["instruction"], r["context"]))
            responses.append(r["response"] + "<|im_end|>")

        p_enc = tokenizer.encode_batch(prompts)
        r_enc = tokenizer.encode_batch(responses)

        self.samples = []
        n_skip = 0
        for p, r in zip(p_enc, r_enc):
            resp = r.ids
            if len(resp) > max_len // 2:                 # режем ответ, но сохраняем im_end
                resp = resp[: max_len // 2 - 1] + [im_end_id]
            budget = max_len - len(resp)
            if len(resp) < 2 or budget < 16:
                n_skip += 1
                continue
            prompt = p.ids[-budget:]                     # хвост промпта: шаблон assistant\n цел
            ids = prompt + resp
            labels = [-100] * len(prompt) + resp
            self.samples.append((ids, labels))
        print(f"Примеров: {len(self.samples):,} (пропущено {n_skip})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate(batch, pad_id):
    n = max(len(ids) for ids, _ in batch)
    n = ((n + 7) // 8) * 8                                # кратно 8 — лучше для тензор-ядер
    xs, ys, ms = [], [], []
    for ids, labels in batch:
        pad = n - len(ids)
        xs.append(ids + [pad_id] * pad)
        ys.append(labels + [-100] * pad)
        ms.append([1] * len(ids) + [0] * pad)
    return (
        torch.tensor(xs, dtype=torch.long),
        torch.tensor(ys, dtype=torch.long),
        torch.tensor(ms, dtype=torch.long),
    )


def shift_loss(logits, labels):
    # logits[i] предсказывает токен i+1  →  сравниваем с labels[i+1]
    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, n = 0.0, 0
    for x, y, m in loader:
        x, y, m = x.to(device), y.to(device), m.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = shift_loss(model(x, attention_mask=m), y)
        if torch.isfinite(loss):
            total += loss.item()
            n += 1
    model.train()
    return total / max(1, n)


def train_sft():
    assert DEVICE == "cuda", "Нужна CUDA"
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    tokenizer = Tokenizer.from_file("tokenizer/tokenizer_chat.json")
    vocab_size = tokenizer.get_vocab_size()
    pad_id = tokenizer.token_to_id("<pad>")

    ckpt_path = "checkpoints/bini_v1_resized.pt"
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    cfg = dict(ckpt.get("config", {}))
    print(f"✅ Загружен {ckpt_path} (step {ckpt.get('step')})")

    keys = ("dim", "n_layers", "n_heads", "n_kv_heads", "max_seq_len", "dropout")
    model_kwargs = {k: cfg[k] for k in keys if k in cfg}
    model = BiniV1(vocab_size=vocab_size, **model_kwargs).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.set_dropout(DROPOUT)

    print("Загрузка d0rj/alpaca-ru...")
    raw = load_dataset("d0rj/alpaca-ru", split="train")
    data = [norm_row(r) for r in raw]
    data = [d for d in data if d["instruction"] and d["response"]]
    g = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(data), generator=g).tolist()
    n_val = max(1, int(len(data) * VAL_FRAC))
    val_rows = [data[i] for i in perm[:n_val]]
    train_rows = [data[i] for i in perm[n_val:]]

    train_ds = SFTDataset(train_rows, tokenizer)
    val_ds = SFTDataset(val_rows, tokenizer)
    coll = partial(collate, pad_id=pad_id)
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2,
                        pin_memory=True, drop_last=True, persistent_workers=True,
                        collate_fn=coll)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=1,
                            pin_memory=True, collate_fn=coll)

    optimizer = model.configure_optimizers(LR, weight_decay=0.1, betas=(0.9, 0.95))

    n_steps = math.ceil(len(loader) * EPOCHS / GRAD_ACCUM)
    warmup = max(1, min(100, n_steps // 10))

    def get_lr(step):
        if step < warmup:
            return LR * (step + 1) / warmup
        d = min(1.0, (step - warmup) / max(1, n_steps - warmup))
        return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * d)))

    def step_opt(step, scale=1.0):
        lr = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        if scale != 1.0:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.mul_(scale)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return lr

    print(f"Оптимизаторных шагов: {n_steps}, warmup {warmup}")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step, micro_step = 0, 0
    best_val = float("inf")

    for epoch in range(EPOCHS):
        pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")
        for x, y, mask in pbar:
            x, y, mask = x.to(DEVICE), y.to(DEVICE), mask.to(DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = shift_loss(model(x, attention_mask=mask), y)
            (loss / GRAD_ACCUM).backward()
            micro_step += 1

            if micro_step % GRAD_ACCUM == 0:
                lr = step_opt(global_step)
                global_step += 1
                pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.1e}")

        left = micro_step % GRAD_ACCUM
        if left:                                   # корректный флеш неполного окна
            step_opt(global_step, scale=GRAD_ACCUM / left)
            global_step += 1
            micro_step += GRAD_ACCUM - left

        vl = evaluate(model, val_loader, DEVICE)
        star = " ⭐" if vl < best_val else ""
        print(f"[VAL] epoch {epoch + 1}: {vl:.4f}{star}")
        cfg_out = dict(cfg)
        cfg_out.update(vocab_size=vocab_size, dropout=DROPOUT)
        if vl < best_val:
            best_val = vl
            torch.save({"model_state_dict": model.state_dict(), "config": cfg_out,
                        "val_loss": vl}, "checkpoints/bini_v1_sft_best.pt")

    cfg_out = dict(cfg)
    cfg_out.update(vocab_size=vocab_size, dropout=DROPOUT)
    torch.save({"model_state_dict": model.state_dict(), "config": cfg_out},
               "checkpoints/bini_v1_sft.pt")
    print(f"✅ SFT готов: checkpoints/bini_v1_sft.pt ({global_step} шагов), best val {best_val:.4f}")


if __name__ == "__main__":
    train_sft()