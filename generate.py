import argparse
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from model import BiniV1


@torch.no_grad()
def generate(prompt, model, tokenizer, max_new_tokens=200, temperature=0.7,
             top_k=40, top_p=0.9, repetition_penalty=1.1):
    device = next(model.parameters()).device
    formatted = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    input_ids = tokenizer.encode(formatted).ids
    input_tensor = torch.tensor([input_ids], device=device)

    model.eval()
    logits, past_kv = model(input_tensor, use_cache=True)
    generated = []

    im_end_id = tokenizer.token_to_id("<|im_end|>")

    for _ in range(max_new_tokens):
        next_logits = logits[:, -1, :] / temperature

        if repetition_penalty != 1.0:
            hist = torch.tensor(
                list(set(input_ids + generated)), device=device, dtype=torch.long
            )
            vals = next_logits[0, hist]
            next_logits[0, hist] = torch.where(
                vals > 0, vals / repetition_penalty, vals * repetition_penalty
            )

        if top_k > 0:
            v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            next_logits[next_logits < v[:, [-1]]] = -float("inf")

        if top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
            probs = F.softmax(sorted_logits, dim=-1)
            cum = probs.cumsum(dim=-1)
            sorted_logits[(cum - probs) > top_p] = -float("inf")
            next_logits = torch.zeros_like(next_logits).scatter_(1, sorted_idx, sorted_logits)

        probs = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

        if next_token.item() == im_end_id:
            break
        generated.append(next_token.item())
        logits, past_kv = model(next_token, past_key_values=past_kv, use_cache=True)

    return tokenizer.decode(generated, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="Привет! Расскажи о себе.")
    ap.add_argument("--ckpt", default="checkpoints/bini_v1_sft.pt")
    ap.add_argument("--max_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--rep_penalty", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = Tokenizer.from_file("tokenizer/tokenizer_chat.json")

    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = ckpt.get("config", {})
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

    # ← FIX: конфиг из чекпоинта
    model_kwargs = {k: cfg[k] for k in
                    ("dim", "n_layers", "n_heads", "n_kv_heads", "max_seq_len", "dropout")
                    if k in cfg}
    model = BiniV1(vocab_size=tokenizer.get_vocab_size(), **model_kwargs).to(device)
    model.load_state_dict(sd)

    print(f"\nUser: {args.prompt}\n")
    print("Assistant:", generate(
        args.prompt, model, tokenizer,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.rep_penalty,
    ))


if __name__ == "__main__":
    main()