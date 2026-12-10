import torch
from torch.utils.data import DataLoader
from datasets import load_from_disk
from transformers import AutoTokenizer
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.architecture import NanoLLM
from inference.generate import TextGenerator

def evaluate_model(
    checkpoint_path: str = "checkpoints/best_model.pt",
    dataset_path: str = "data/processed/combined_dataset",
    num_samples: int = 100
):
    """Оценка модели на тестовых данных"""
    
    print("=" * 60)
    print("📊 Оценка модели")
    print("=" * 60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Загрузка токенизатора
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Загрузка модели
    print("\n🏗️  Загрузка модели...")
    model = NanoLLM(
        vocab_size=len(tokenizer),
        dim=512,
        n_layers=8,
        n_heads=8,
        n_kv_heads=2,
        hidden_dim=1408,
    ).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Загрузка данных
    print("\n📥 Загрузка тестовых данных...")
    dataset = load_from_disk(dataset_path)
    
    # Семплирование
    if len(dataset) > num_samples:
        dataset = dataset.shuffle(seed=42).select(range(num_samples))
    
    # Генератор
    generator = TextGenerator(model, tokenizer, device)
    
    # Оценка
    print("\n🎯 Оценка...")
    results = []
    
    for i, example in enumerate(dataset):
        text = example["text"]
        
        # Разделяем на prompt и expected
        if "Ответ:" in text:
            parts = text.split("Ответ:")
            prompt = parts[0] + "Ответ:"
            expected = parts[1].strip()
        else:
            prompt = text[:len(text)//2]
            expected = text[len(text)//2:]
        
        # Генерация
        generated = generator.generate(
            prompt,
            max_new_tokens=100,
            temperature=0.7,
            do_sample=True
        )[0]
        
        # Извлекаем только ответ
        if "Ответ:" in generated:
            generated = generated.split("Ответ:")[-1].strip()
        
        results.append({
            'prompt': prompt,
            'expected': expected,
            'generated': generated
        })
        
        if (i + 1) % 10 == 0:
            print(f"   Обработано {i + 1}/{len(dataset)}")
    
    # Простая метрика: процент совпадений первых 50 символов
    matches = 0
    for result in results:
        expected = result['expected'][:50]
        generated = result['generated'][:50]
        
        if expected in generated or generated in expected:
            matches += 1
    
    accuracy = matches / len(results) * 100
    
    print("\n📈 Результаты:")
    print(f"   Всего примеров: {len(results)}")
    print(f"   Совпадений: {matches}")
    print(f"   Accuracy: {accuracy:.2f}%")
    
    # Примеры
    print("\n💬 Примеры генерации:")
    for i in range(min(3, len(results))):
        print(f"\n--- Пример {i+1} ---")
        print(f"Prompt: {results[i]['prompt'][:100]}...")
        print(f"Expected: {results[i]['expected'][:100]}...")
        print(f"Generated: {results[i]['generated'][:100]}...")
    
    return results

if __name__ == "__main__":
    evaluate_model()