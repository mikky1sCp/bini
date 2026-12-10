from transformers import AutoTokenizer
from typing import List, Optional

class NanoTokenizer:
    """Обертка над токенизатором с дополнительными методами"""
    
    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Настраиваем pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Специальные токены для задач
        self.special_tokens = {
            "reasoning": "<|reasoning|>",
            "chat": "<|chat|>",
            "conversation": "<|conversation|>",
            "qa": "<|qa|>",
            "math": "<|math|>",
            "code": "<|code|>"
        }
        
        # Добавляем специальные токены
        self._add_special_tokens()
    
    def _add_special_tokens(self):
        """Добавление специальных токенов в токенизатор"""
        special_tokens_list = list(self.special_tokens.values())
        self.tokenizer.add_special_tokens({
            'additional_special_tokens': special_tokens_list
        })
    
    def encode(self, text: str, **kwargs) -> List[int]:
        """Кодирование текста в токены"""
        return self.tokenizer.encode(text, **kwargs)
    
    def decode(self, tokens: List[int], **kwargs) -> str:
        """Декодирование токенов в текст"""
        return self.tokenizer.decode(tokens, **kwargs)
    
    def batch_encode(self, texts: List[str], **kwargs) -> dict:
        """Пакетное кодирование"""
        return self.tokenizer(texts, **kwargs)
    
    def get_vocab_size(self) -> int:
        """Получение размера словаря"""
        return len(self.tokenizer)
    
    def get_token_id(self, token: str) -> int:
        """Получение ID токена"""
        return self.tokenizer.convert_tokens_to_ids(token)
    
    def create_prompt(self, task: str, instruction: str, input_text: str = "") -> str:
        """Создание промпта для конкретной задачи"""
        task_token = self.special_tokens.get(task, "")
        
        if input_text:
            return f"""{task_token}
Инструкция: {instruction}
Ввод: {input_text}
Ответ:"""
        else:
            return f"""{task_token}
Инструкция: {instruction}
Ответ:"""
    
    def create_chat_prompt(self, messages: List[dict]) -> str:
        """Создание промпта для чата"""
        prompt = f"{self.special_tokens['conversation']}\n"
        
        for msg in messages:
            role = msg.get('role', 'user')
            content = msg.get('content', '')
            
            if role == 'user':
                prompt += f"Пользователь: {content}\n"
            elif role == 'assistant':
                prompt += f"Ассистент: {content}\n"
        
        prompt += "Ассистент:"
        return prompt