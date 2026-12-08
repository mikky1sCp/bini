"""
Чат-интерфейс для Bini v1 (tkinter).
Запуск:  python chat.py --ckpt checkpoints/bini_v1_sft.pt --tokenizer tokenizer/tokenizer_chat.json
"""
import argparse
import threading
import tkinter as tk
from tkinter import scrolledtext, font as tkfont
import torch
from tokenizers import Tokenizer
from model import BiniV1


# ---------- Генерация (адаптировано из generate.py) ----------

@torch.no_grad()
def generate_streaming(messages, model, tokenizer, max_new_tokens=512,
                       temperature=0.7, top_k=40, top_p=0.9,
                       repetition_penalty=1.1, on_token=None):
    """
    messages: список {"role": "user"|"assistant", "content": str}
    on_token: колбэк, вызывается для каждого нового токена (текст-кусок).
    Возвращает полный ответ строкой.
    """
    device = next(model.parameters()).device
    model.eval()

    im_start_id = tokenizer.token_to_id("<|im_start|>")
    im_end_id = tokenizer.token_to_id("<|im_end|>")
    eos_id = tokenizer.token_to_id("<eos>")
    stop_ids = {i for i in (im_end_id, im_start_id, eos_id) if i is not None}

    # Формируем промпт из истории
    parts = []
    for m in messages:
        role = m["role"]
        parts.append(f"<|im_start|>{role}\n{m['content']}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    prompt = "".join(parts)

    input_ids = tokenizer.encode(prompt).ids
    max_seq = getattr(model, "max_seq_len", 2048)

    # Если история слишком длинная — режем старые сообщения с головы,
    # но всегда оставляем хотя бы последнее user-сообщение + ассистент-префикс.
    if len(input_ids) >= max_seq:
        input_ids = input_ids[-(max_seq - 1):]
    max_new_tokens = max(1, min(max_new_tokens, max_seq - len(input_ids)))

    x = torch.tensor([input_ids], device=device, dtype=torch.long)
    logits, past_kv = model(x, use_cache=True)

    generated = []
    seen = set(input_ids)
    full_text = ""

    for _ in range(max_new_tokens):
        next_logits = logits[:, -1, :].float()

        if repetition_penalty != 1.0:
            hist = torch.tensor(sorted(seen), device=device, dtype=torch.long)
            vals = next_logits[0, hist]
            next_logits[0, hist] = torch.where(
                vals > 0, vals / repetition_penalty, vals * repetition_penalty
            )

        if temperature <= 0:
            next_token = next_logits.argmax(dim=-1, keepdim=True)
        else:
            next_logits = next_logits / temperature
            if top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = -float("inf")
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(next_logits, descending=True)
                probs = torch.nn.functional.softmax(sorted_logits, dim=-1)
                cum = probs.cumsum(dim=-1)
                sorted_logits[(cum - probs) > top_p] = -float("inf")
                next_logits = torch.zeros_like(next_logits).scatter_(1, sorted_idx, sorted_logits)
            probs = torch.nn.functional.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        tid = next_token.item()
        if tid in stop_ids:
            break
        generated.append(tid)
        seen.add(tid)

        # Декодим и отдаём только «хвост» — то, что ещё не отправляли
        new_text = tokenizer.decode(generated, skip_special_tokens=True)
        if on_token is not None:
            on_token(new_text[len(full_text):])
        full_text = new_text

        logits, past_kv = model(next_token, past_key_values=past_kv, use_cache=True)

    return full_text.strip()


# ---------- UI ----------

class ChatApp:
    def __init__(self, root, model, tokenizer, args):
        self.root = root
        self.model = model
        self.tokenizer = tokenizer
        self.args = args
        self.history = []          # список {"role": ..., "content": ...}
        self.is_generating = False

        self._build_ui()

    def _build_ui(self):
        self.root.title("Bini v1 — чат")
        self.root.geometry("900x700")
        self.root.configure(bg="#1e1e1e")

        # --- Шапка с настройками ---
        top = tk.Frame(self.root, bg="#1e1e1e")
        top.pack(fill="x", padx=10, pady=(10, 0))

        tk.Label(top, text="Температура:", bg="#1e1e1e", fg="#ddd").pack(side="left")
        self.temp_var = tk.DoubleVar(value=self.args.temperature)
        tk.Scale(top, from_=0.0, to=2.0, resolution=0.1, orient="horizontal",
                 variable=self.temp_var, bg="#1e1e1e", fg="#ddd",
                 troughcolor="#333", length=160).pack(side="left", padx=5)

        tk.Label(top, text="Макс. токенов:", bg="#1e1e1e", fg="#ddd").pack(side="left", padx=(20, 0))
        self.max_tok_var = tk.IntVar(value=self.args.max_tokens)
        tk.Spinbox(top, from_=32, to=2048, textvariable=self.max_tok_var,
                   width=6, bg="#2b2b2b", fg="#ddd").pack(side="left", padx=5)

        tk.Button(top, text="🔄 Новый чат", command=self.new_chat,
                  bg="#2d6cdf", fg="white", relief="flat", padx=10).pack(side="right")

        # --- Окно диалога ---
        self.chat_box = scrolledtext.ScrolledText(
            self.root, wrap="word", state="disabled",
            bg="#1e1e1e", fg="#ddd", insertbackground="#ddd",
            font=("Consolas", 11), padx=10, pady=10,
            relief="flat", borderwidth=0
        )
        self.chat_box.pack(fill="both", expand=True, padx=10, pady=10)

        # Теги для раскраски ролей
        self.chat_box.tag_config("user", foreground="#6ec6ff",
                                 font=("Consolas", 11, "bold"))
        self.chat_box.tag_config("assistant", foreground="#c5e1a5",
                                 font=("Consolas", 11))
        self.chat_box.tag_config("system", foreground="#888",
                                 font=("Consolas", 10, "italic"))

        # --- Поле ввода ---
        bottom = tk.Frame(self.root, bg="#1e1e1e")
        bottom.pack(fill="x", padx=10, pady=(0, 10))

        self.input_box = tk.Text(bottom, height=3, bg="#2b2b2b", fg="#ddd",
                                 insertbackground="#ddd", font=("Consolas", 11),
                                 relief="flat", wrap="word")
        self.input_box.pack(side="left", fill="both", expand=True, padx=(0, 10))
        self.input_box.bind("<Return>", self._on_enter)
        self.input_box.bind("<Shift-Return>", self._on_shift_enter)

        self.send_btn = tk.Button(bottom, text="Отправить ▶", command=self.send_message,
                                  bg="#2d6cdf", fg="white", relief="flat",
                                  padx=15, font=("Consolas", 11, "bold"))
        self.send_btn.pack(side="right", fill="y")

        self._append_system("Модель загружена. Нажмите Enter для отправки, Shift+Enter — новая строка.")

    # --- Обработчики клавиш ---
    def _on_enter(self, event):
        if not event.state & 0x1:     # без Shift
            self.send_message()
            return "break"

    def _on_shift_enter(self, event):
        return None                   # обычная новая строка

    # --- Вставка текста в чат ---
    def _append_text(self, text, tag=None):
        self.chat_box.configure(state="normal")
        self.chat_box.insert("end", text, tag)
        self.chat_box.see("end")
        self.chat_box.configure(state="disabled")

    def _append_system(self, text):
        self._append_text(text + "\n\n", "system")

    def _append_message(self, role, content):
        label = "Вы" if role == "user" else "Бини"
        self._append_text(f"{label}:\n", role)
        self._append_text(content + "\n\n", role)

    # --- Действия ---
    def new_chat(self):
        self.history.clear()
        self.chat_box.configure(state="normal")
        self.chat_box.delete("1.0", "end")
        self.chat_box.configure(state="disabled")
        self._append_system("Диалог очищен. Начните с нового сообщения.")

    def _set_generating(self, state: bool):
        self.is_generating = state
        self.send_btn.configure(state="disabled" if state else "normal",
                                text="Генерация..." if state else "Отправить ▶")
        self.input_box.configure(state="disabled" if state else "normal")

    def send_message(self):
        if self.is_generating:
            return
        user_text = self.input_box.get("1.0", "end").strip()
        if not user_text:
            return
        self.input_box.delete("1.0", "end")

        # Добавляем сообщение пользователя в UI и в историю
        self._append_message("user", user_text)
        self.history.append({"role": "user", "content": user_text})

        # Заготовка под ответ ассистента
        self._append_text("Бини:\n", "assistant")
        self._assistant_start = self.chat_box.index("end-1c")
        self._assistant_text = ""

        self._set_generating(True)

        # Генерация в отдельном потоке, чтобы не морозить UI
        def worker():
            try:
                def on_token(chunk):
                    # Вызов из другого потока — планируем в главном
                    self.root.after(0, self._on_token, chunk)

                answer = generate_streaming(
                    self.history, self.model, self.tokenizer,
                    max_new_tokens=self.max_tok_var.get(),
                    temperature=self.temp_var.get(),
                    top_k=self.args.top_k,
                    top_p=self.args.top_p,
                    repetition_penalty=self.args.rep_penalty,
                    on_token=on_token,
                )
                self.root.after(0, self._on_done, answer)
            except Exception as e:
                self.root.after(0, self._on_error, str(e))

        threading.Thread(target=worker, daemon=True).start()

    def _on_token(self, chunk):
        if not chunk:
            return
        self._assistant_text += chunk
        self.chat_box.configure(state="normal")
        self.chat_box.insert("end", chunk, "assistant")
        self.chat_box.see("end")
        self.chat_box.configure(state="disabled")

    def _on_done(self, answer):
        self.history.append({"role": "assistant", "content": answer.strip()})
        self._append_text("\n")
        self._set_generating(False)
        self.input_box.focus_set()

    def _on_error(self, err):
        self._append_text(f"\n[ошибка: {err}]\n\n", "system")
        self._set_generating(False)


# ---------- Точка входа ----------

def load_model(ckpt_path, tokenizer_path, device):
    tokenizer = Tokenizer.from_file(tokenizer_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = ckpt.get("config", {})
    sd = ckpt.get("model_state_dict", ckpt)
    keys = ("dim", "n_layers", "n_heads", "n_kv_heads", "max_seq_len", "dropout")
    model_kwargs = {k: cfg[k] for k in keys if k in cfg}
    model = BiniV1(vocab_size=tokenizer.get_vocab_size(), **model_kwargs).to(device)
    model.load_state_dict(sd)
    model.set_dropout(0.0)
    model.eval()
    return model, tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/bini_v1_sft.pt")
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer_chat.json")
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--rep_penalty", type=float, default=1.1)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Загрузка модели из {args.ckpt} ({device})...")
    model, tokenizer = load_model(args.ckpt, args.tokenizer, device)
    print("Модель готова. Открываю чат...")

    root = tk.Tk()
    ChatApp(root, model, tokenizer, args)
    root.mainloop()


if __name__ == "__main__":
    main()