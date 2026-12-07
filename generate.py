import argparse

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from model import BiniV1


@torch.no_grad()
def generate(prompt, model, tokenizer, max_new_tokens=200, temperature=0.7,
             top_k=40, top_p=0.9, repetition_penalty=1.1, stream=False):
    device = next(model.parameters()).device
    model.eval()

    im_end_id = tokenizer.token_to_id("<|im_end|>")
    im_start_id = tokenizer.token_to_id("<|im_start|>")
    eos_id = tokenizer.token_to_id("<eos>")
    assert im_end_id is not None and im_start_id is not None, "Нужен tokenizer_chat.json"
    stop_ids = {i for i in (im_end_id, im_start_id, eos_id) if i is not None}

    formatted = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    input_ids = tokenizer.encode(formatted).ids

    max_seq = getattr(model, "max_seq_len", 2048)
    if len(input_ids) >= max_seq:                       # оставляем место под генерацию
        input_ids = input_ids[-(max_seq - 1):]
    max_new_tokens = max(1, min(max_new_tokens, max_seq - len(input_ids)))

    x = torch.tensor([input_ids], device=device, dtype=torch.long)
    logits, past_kv = model(x, use_cache=True)

    generated = []
    seen = set(input_ids)
    printed = ""

    for _ in range(max_new_tokens):
        next_logits = logits[:, -1, :].float()

        if repetition_penalty != 1.0:
            hist = torch.tensor(sorted(seen), device=device, dtype=torch.long)
            vals = next_logits[0, hist]
            next_logits[0, hist] = torch.where(
                vals > 0, vals / repetition_penalty, vals * repetition_penalty
            )

        if temperature <= 0:                            # greedy
            next_token = next_logits.argmax(dim=-1, keepdim=True)
        else:
            next_logits = next_logits / temperature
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

        tid = next_token.item()
        if tid in stop_ids:
            break
        generated.append(tid)
        seen.add(tid)

        if stream:
            text = tokenizer.decode(generated, skip_special_tokens=True)
            print(text[len(printed):], end="", flush=True)
            printed = text

        logits, past_kv = model(next_token, past_key_values=past_kv, use_cache=True)

    if stream:
        print()
    return tokenizer.decode(generated, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="Привет! Расскажи о себе.")
    ap.add_argument("--ckpt", default="checkpoints/bini_v1_sft.pt")
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer_chat.json")
    ap.add_argument("--max_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--rep_penalty", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--stream", action="store_true")
    args = ap.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = Tokenizer.from_file(args.tokenizer)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    cfg = ckpt.get("config", {})
    sd = ckpt.get("model_state_dict", ckpt)

    keys = ("dim", "n_layers", "n_heads", "n_kv_heads", "max_seq_len", "dropout")
    model_kwargs = {k: cfg[k] for k in keys if k in cfg}
    model = BiniV1(vocab_size=tokenizer.get_vocab_size(), **model_kwargs).to(device)
    model.load_state_dict(sd)
    model.set_dropout(0.0)

    print(f"\nUser: {args.prompt}\n")
    print("Assistant:", end=" " if args.stream else "\n")
    out = generate(
        args.prompt, model, tokenizer,
        max_new_tokens=args.max_tokens, temperature=args.temperature,
        top_k=args.top_k, top_p=args.top_p,
        repetition_penalty=args.rep_penalty, stream=args.stream,
    )
    if not args.stream:
        print(out)


if __name__ == "__main__":
    main()