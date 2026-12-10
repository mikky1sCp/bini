from datasets import load_dataset
from transformers import AutoTokenizer
import json

class MultiTaskDataset:
    def __init__(self, tokenizer_name="Qwen/Qwen2.5-0.5B"):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Специальные токены для разных задач
        self.task_tokens = {
            "reasoning": "<|reasoning|>",
            "chat": "<|chat|>",
            "conversation": "<|conversation|>",
            "qa": "<|qa|>"
        }
    
    def format_reasoning(self, question, answer):
        """Формат для математических/логических задач"""
        return f"""{self.task_tokens['reasoning']}
Вопрос: {question}
Решение: {answer}
"""
    
    def format_chat(self, instruction, response, input_text=""):
        """Формат для чат-бота"""
        if input_text:
            return f"""{self.task_tokens['chat']}
Инструкция: {instruction}
Ввод: {input_text}
Ответ: {response}
"""
        else:
            return f"""{self.task_tokens['chat']}
Инструкция: {instruction}
Ответ: {response}
"""
    
    def format_conversation(self, messages):
        """Формат для диалога"""
        text = f"{self.task_tokens['conversation']}\n"
        for msg in messages:
            role = "Пользователь" if msg["role"] == "user" else "Ассистент"
            text += f"{role}: {msg['content']}\n"
        return text
    
    def load_reasoning_data(self):
        """Загружаем данные для рассуждений (математика)"""
        print("📥 Загружаем данные для рассуждений...")
        dataset = load_dataset("openai/gsm8k", "main", split="train")
        
        def format_example(example):
            return {
                "text": self.format_reasoning(example["question"], example["answer"])
            }
        
        return dataset.map(format_example, remove_columns=["question", "answer"])
    
    def load_chat_data(self):
        """Загружаем русские чат-данные"""
        print("📥 Загружаем русские чат-данные...")
        dataset = load_dataset("IlyaGusev/saiga_mistral_9b_train", split="train")
        
        def format_example(example):
            messages = example.get("messages", [])
            if len(messages) >= 2:
                user_msg = messages[0].get("content", "")
                assistant_msg = messages[1].get("content", "")
                return {
                    "text": self.format_chat(user_msg, assistant_msg)
                }
            return None
        
        dataset = dataset.map(format_example, remove_columns=dataset.column_names)
        return dataset.filter(lambda x: x is not None)
    
    def load_qa_data(self):
        """Загружаем QA данные"""
        print("📥 Загружаем QA данные...")
        dataset = load_dataset("tatsu-lab/alpaca", split="train")
        
        def format_example(example):
            input_text = example.get("input", "")
            return {
                "text": self.format_chat(
                    example["instruction"],
                    example["output"],
                    input_text
                )
            }
        
        return dataset.map(format_example, remove_columns=["instruction", "input", "output"])
    
    def load_all_datasets(self):
        """Загружаем все датасеты и объединяем"""
        reasoning = self.load_reasoning_data()
        chat = self.load_chat_data()
        qa = self.load_qa_data()
        
        # Объединяем с весами (больше чат-данных)
        from datasets import concatenate_datasets, Dataset
        
        # Семплируем для баланса
        reasoning_sampled = reasoning.shuffle(seed=42).select(range(min(5000, len(reasoning))))
        chat_sampled = chat.shuffle(seed=42).select(range(min(10000, len(chat))))
        qa_sampled = qa.shuffle(seed=42).select(range(min(10000, len(qa))))
        
        combined = concatenate_datasets([reasoning_sampled, chat_sampled, qa_sampled])
        combined = combined.shuffle(seed=42)
        
        print(f"✅ Объединено {len(combined)} примеров")
        return combined