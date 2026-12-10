import torch
from transformers import AutoTokenizer
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.architecture import NanoLLM

class NanoChat:
    def __init__(self, checkpoint_path="checkpoints/best_model.pt"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Токенизатор
        self.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Модель
        self.model = NanoLLM(
            vocab_size=len(self.tokenizer),
            dim=512,
            n_layers=8,
            n_heads=8,
            n_kv_heads=2,
            hidden_dim=1408,
        ).to(self.device)
        
        # Загрузка весов
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"✅ Модель загружена на {self.device}")
    
    def generate(self, prompt, max_new_tokens=256, temperature=0.7, top_p=0.9):
        """Генерация текста"""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response
    
    def chat(self, user_message, task="chat"):
        """Чат с моделью"""
        task_tokens = {
            "reasoning": "<|reasoning|>",
            "chat": "<|chat|>",
            "conversation": "<|conversation|>",
            "qa": "<|qa|>"
        }
        
        if task == "chat":
            prompt = f"""{task_tokens['chat']}
Инструкция: Ответь на вопрос пользователя.
Ввод: {user_message}
Ответ:"""
        elif task == "reasoning":
            prompt = f"""{task_tokens['reasoning']}
Вопрос: {user_message}
Решение:"""
        else:
            prompt = f"""{task_tokens['conversation']}
Пользователь: {user_message}
Ассистент:"""
        
        response = self.generate(prompt)
        
        # Извлекаем только ответ
        if "Ответ:" in response:
            response = response.split("Ответ:")[-1].strip()
        elif "Ассистент:" in response:
            response = response.split("Ассистент:")[-1].strip()
        
        return response

def main():
    print("=" * 60)
    print("💬 NanoChat - Интерактивный чат")
    print("=" * 60)
    print("Введите 'quit' для выхода")
    print("Введите 'task:<тип>' для смены режима (chat/reasoning/conversation)")
    print("=" * 60)
    
    chat = NanoChat()
    task = "chat"
    
    while True:
        user_input = input("\n👤 Вы: ").strip()
        
        if user_input.lower() == 'quit':
            print("👋 До свидания!")
            break
        
        if user_input.lower().startswith('task:'):
            task = user_input.split(':')[1].strip()
            print(f"✅ Режим изменен на: {task}")
            continue
        
        if not user_input:
            continue
        
        print("\n🤖 Ассистент: ", end="", flush=True)
        response = chat.chat(user_input, task=task)
        print(response)

if __name__ == "__main__":
    main()