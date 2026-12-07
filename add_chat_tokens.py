"""Расширяет токенизатор чат-токенами и resize'ит эмбеддинги (tied lm_head)."""
import re
from pathlib import Path

import torch
from tokenizers import Tokenizer, AddedToken

from model import BiniV1

NEW_TOKENS = ["<|im_start|>", "<|im_end|>", "<|user|>", "<|assistant|>"]


def ckpt_step(p: Path) -> int:
    m = re.search(r"step_(\d+)", p.name)
    return int(m.group(1)) if m else -1


def main():
    tok = Tokenizer.from_file("tokenizer/tokenizer.json")
    old_vocab = tok.get_vocab_size()
    tok.add_special_tokens([
        AddedToken(t, single_word=False, lstrip=False, rstrip=False,
                   normalized=False, special=True)
        for t in NEW_TOKENS
    ])
    new_vocab = tok.get_vocab_size()
    tok.save("tokenizer/tokenizer_chat.json")
    print(f"✅ Токенизатор: {old_vocab} → {new_vocab}")

    for t in NEW_TOKENS:
        enc = tok.encode(t)
        assert enc.tokens == [t], f"{t} разбился: {enc.tokens}"
        print(f"   {t:14s} -> id {tok.token_to_id(t)}")

    ckpt_path = Path("checkpoints/bini_v1_final.pt")
    if not ckpt_path.exists():
        cands = sorted(Path("checkpoints").glob("bini_v1_step_*.pt"), key=ckpt_step)
        if not cands:
            raise FileNotFoundError("Нет чекпоинта pretrain. Сначала train.py")
        ckpt_path = cands[-1]        # ← числовая сортировка, не лексикографическая
    print(f"Загружаю {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = dict(ckpt.get("config", {}))
    sd = ckpt["model_state_dict"]

    old_emb = sd["token_emb.weight"]
    assert old_emb.shape[0] == old_vocab, f"{old_emb.shape[0]} != {old_vocab}"
    dim = old_emb.shape[1]
    n_new = new_vocab - old_vocab
    assert n_new > 0, "Новых токенов нет"

    # стартуем со среднего эмбеддинга, а не с шума (tied lm_head -> адекватные логиты)
    mean = old_emb.float().mean(dim=0, keepdim=True)
    noise = torch.randn(n_new, dim) * 0.01
    new_rows = (mean + noise).to(old_emb.dtype)
    new_emb = torch.cat([old_emb, new_rows], dim=0)
    sd["token_emb.weight"] = new_emb
    sd["lm_head.weight"] = new_emb

    keys = ("dim", "n_layers", "n_heads", "n_kv_heads", "max_seq_len", "dropout")
    model_kwargs = {k: cfg[k] for k in keys if k in cfg}
    model = BiniV1(vocab_size=new_vocab, **model_kwargs)
    model.load_state_dict(sd)
    print(f"✅ Модель расширена: vocab={new_vocab}")

    cfg["vocab_size"] = new_vocab
    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(
        {"step": ckpt.get("step", 0), "model_state_dict": model.state_dict(), "config": cfg},
        "checkpoints/bini_v1_resized.pt",
    )
    print("✅ Сохранено: checkpoints/bini_v1_resized.pt")


if __name__ == "__main__":
    main()