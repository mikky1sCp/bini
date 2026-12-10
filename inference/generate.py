import torch
import torch.nn.functional as F
from typing import Optional, List

class TextGenerator:
    """Генерация текста с различными стратегиями"""
    
    def __init__(self, model, tokenizer, device: str = 'cuda'):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.to(device)
        self.model.eval()
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        do_sample: bool = True,
        num_return_sequences: int = 1,
    ) -> List[str]:
        """Генерация текста"""
        
        # Токенизация
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.device)
        
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        
        # Генерация
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                do_sample=do_sample,
                num_return_sequences=num_return_sequences,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.tokenizer.eos_token_id,
            )
        
        # Декодирование
        responses = []
        for output in outputs:
            response = self.tokenizer.decode(
                output,
                skip_special_tokens=True
            )
            responses.append(response)
        
        return responses
    
    def generate_beam(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        num_beams: int = 5,
        length_penalty: float = 1.0,
    ) -> List[str]:
        """Генерация с beam search"""
        
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                length_penalty=length_penalty,
                early_stopping=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        
        responses = [
            self.tokenizer.decode(output, skip_special_tokens=True)
            for output in outputs
        ]
        
        return responses