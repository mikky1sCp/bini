"""
SFT для Bini v1 — русский.
- d0rj/alpaca-ru
- attention_mask, pad_id из токенизатора
- micro_step через эпохи (не i+1)
- config из чекпоинта
"""
import math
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
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class SFTDataset(Dataset):
    def __init__(self, data_list, tokenizer, max_len=MAX_LEN):
        self.data = data_list
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.pad_id = tokenizer.token_to_id("<pad>")
        assert self.pad_id is not None, "<pad> нет в словаре"

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        ctx = item.get("context") or ""
        prompt = (
            f"<|im_start|>user\n{item['instruction']}"
            f"{(' ' + ctx) if ctx else ''}"
            f"<|im_end|>\n<|im_start|>assistant\n"
        )
        response = f"{item['response']}<|im_end|>"

        prompt_ids = self.tokenizer.encode(prompt).ids
        response_ids = self.tokenizer.encode(response).ids

        input_ids = (prompt_ids + response_ids)[: self.max_len]
        labels = ([-100] * len(prompt_ids) + response_ids)[: self.max_len]
        pad_len = self.max_len - len(input_ids)

        attn_mask = [1] * len(input_ids) + [0] * pad_len
        input_ids = input_ids + [self.pad_id] * pad_len
        labels = labels + [-100] * pad_len

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
            torch.tensor(attn_mask, dtype=torch.long),
        )


def _norm(r):
    return {
        "instruction": (r.get("instruction") or r.get("prompt") or "").strip(),
        "context": (r.get("input") or r.get("context") or "").strip(),
        "response": (r.get("output") or r.get("response") or "").strip(),
    }


def train_sft():
    tokenizer = Tokenizer.from_file("tokenizer/tokenizer_chat.json")
    vocab_size = tokenizer.get_vocab_size()
    print(f"Vocab: {vocab_size}")

    ckpt_path = "checkpoints/bini_v1_resized.pt"
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    cfg = ckpt.get("config", {})
    print(f"✅ Загружен {ckpt_path} (step {ckpt.get('step')})")

    # ← FIX: конфиг из чекпоинта
    model_kwargs = {k: cfg[k] for k in
                    ("dim", "n_layers", "n_heads", "n_kv_heads", "max_seq_len", "dropout")
                    if k in cfg}
    model = BiniV1(vocab_size=vocab_size, **model_kwargs).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])

    # ← FIX: русский SFT-датасет (d0rj/alpaca-ru — чистый, ~47k)
    print("Загрузка d0rj/alpaca-ru...")
    raw = load_dataset("d0rj/alpaca-ru", split="train")
    data = [_norm(r) for r in raw]
    data = [d for d in data if d["instruction"] and d["response"]]
    print(f"Примеров после фильтра: {len(data)}")

    dataset = SFTDataset(data, tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=2, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR,
                                  weight_decay=0.1, betas=(0.9, 0.95))
    total_micro = len(loader) * EPOCHS
    n_steps = math.ceil(total_micro / GRAD_ACCUM)
    warmup = min(100, n_steps // 10)

    def get_lr(step):
        if step < warmup:
            return LR * (step + 1) / warmup
        decay = (step - warmup) / max(1, n_steps - warmup)
        return LR * 0.5 * (1 + math.cos(math.pi * decay))

    def step_opt(global_step):
        lr = get_lr(global_step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return lr

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    micro_step = 0   # ← FIX: счётчик вне цикла эпох, градиенты не «переезжают»

    for epoch in range(EPOCHS):
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for x, y, mask in pbar:
            x, y, mask = x.to(DEVICE), y.to(DEVICE), mask.to(DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x, attention_mask=mask)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            (loss / GRAD_ACCUM).backward()
            micro_step += 1
            if micro_step % GRAD_ACCUM == 0:
                lr = step_opt(global_step)
                global_step += 1
                pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.1e}")

    # финальный флеш
    if micro_step % GRAD_ACCUM != 0:
        step_opt(global_step)
        global_step += 1

    save_cfg = dict(cfg)
    save_cfg["vocab_size"] = vocab_size
    torch.save(
        {"model_state_dict": model.state_dict(), "config": save_cfg},
        "checkpoints/bini_v1_sft.pt",
    )
    print(f"✅ SFT готов: checkpoints/bini_v1_sft.pt ({global_step} шагов)")


if __name__ == "__main__":
    train_sft()