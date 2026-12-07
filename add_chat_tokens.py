"""Расширяет токенизатор чат-токенами и resize'ит эмбеддинги."""
import torch
from pathlib import Path
from tokenizers import Tokenizer
from model import BiniV1

OLD_VOCAB = 32000
NEW_TOKENS = ["<|im_start|>", "<|im_end|>", "<|user|>", "<|assistant|>"]


def main():
    tok = Tokenizer.from_file("tokenizer/tokenizer.json")
    tok.add_special_tokens(NEW_TOKENS)
    tok.save("tokenizer/tokenizer_chat.json")
    new_vocab = tok.get_vocab_size()
    print(f"✅ Токенизатор: {OLD_VOCAB} → {new_vocab}")

    # sanity-check: новые токены должны быть едиными
    probe = tok.encode("<|im_start|>").tokens
    assert probe == ["<|im_start|>"], f"<|im_start|> разбился на куски: {probe}"

    ckpt_path = Path("checkpoints/bini_v1_final.pt")
    if not ckpt_path.exists():
        cands = sorted(Path("checkpoints").glob("bini_v1_step_*.pt"))
        if not cands:
            raise FileNotFoundError("Нет чекпоинта pretrain. Сначала train.py")
        ckpt_path = cands[-1]
    print(f"Загружаю {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt.get("config", {})
    sd = ckpt["model_state_dict"]
    old_emb = sd["token_emb.weight"]
    dim = old_emb.shape[1]
    assert old_emb.shape[0] == OLD_VOCAB, f"Неожиданный vocab: {old_emb.shape[0]}"

    n_new = new_vocab - OLD_VOCAB
    new_rows = torch.randn(n_new, dim) * 0.02
    new_emb = torch.cat([old_emb, new_rows], dim=0)
    sd["token_emb.weight"] = new_emb
    sd["lm_head.weight"] = new_emb  # weight tying

    # ← FIX: прокидываем конфиг из чекпоинта, не дефолты
    model_kwargs = {k: cfg[k] for k in
                    ("dim", "n_layers", "n_heads", "n_kv_heads", "max_seq_len", "dropout")
                    if k in cfg}
    model = BiniV1(vocab_size=new_vocab, **model_kwargs)
    model.load_state_dict(sd)
    print(f"✅ Модель расширена: vocab={new_vocab}")

    Path("checkpoints").mkdir(exist_ok=True)
    save_cfg = dict(cfg)
    save_cfg["vocab_size"] = new_vocab
    torch.save(
        {"step": ckpt.get("step", 0),
         "model_state_dict": model.state_dict(),
         "config": save_cfg},
        "checkpoints/bini_v1_resized.pt",
    )
    print("✅ Сохранено: checkpoints/bini_v1_resized.pt")


if __name__ == "__main__":
    main()