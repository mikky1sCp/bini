import torch
from torch.utils.data import DataLoader
from datasets import Dataset
from transformers import AutoTokenizer
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.architecture import NanoLLM
from data.datasets import MultiTaskDataset
from training.trainer import Trainer

def tokenize_function(examples, tokenizer, max_seq_len=512):
    """Токенизация с правильным masking"""
    tokens = tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_seq_len,
        padding="max_length",
        return_tensors="pt"
    )
    
    # Masking padding tokens в loss
    labels = tokens["input_ids"].clone()
    labels[labels == tokenizer.pad_token_id] = -100
    
    tokens["labels"] = labels
    return tokens

def main():
    print("=" * 60)
    print("🚀 NanoLLM Training Pipeline")
    print("=" * 60)
    
    # Создаем директории
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    # Инициализация
    print("\n📦 Инициализация...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Загрузка данных
    print("\n📊 Загрузка данных...")
    dataset_builder = MultiTaskDataset()
    dataset = dataset_builder.load_all_datasets()
    
    # Разделение на train/val
    split = dataset.train_test_split(test_size=0.05, seed=42)
    train_dataset = split["train"]
    val_dataset = split["test"]
    
    print(f"📈 Train: {len(train_dataset)} examples")
    print(f"📉 Val: {len(val_dataset)} examples")
    
    # Токенизация
    print("\n🔤 Токенизация...")
    train_dataset = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=["text"]
    )
    val_dataset = val_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=["text"]
    )
    
    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    # Модель
    print("\n🏗️  Создание модели...")
    model = NanoLLM(
        vocab_size=len(tokenizer),
        dim=512,
        n_layers=8,
        n_heads=8,
        n_kv_heads=2,
        hidden_dim=1408,
    )
    
    # Trainer
    print("\n🎯 Инициализация trainer...")
    trainer = Trainer(model, "configs/train_config.yaml")
    
    # Обучение
    print("\n🚀 Начинаем обучение...")
    num_epochs = 3
    for epoch in range(num_epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{num_epochs}")
        print(f"{'='*60}")
        
        train_loss = trainer.train_epoch(train_loader)
        val_loss = trainer.validate(val_loader)
        
        print(f"\n📊 Epoch {epoch + 1} Summary:")
        print(f"   Train Loss: {train_loss:.4f}")
        print(f"   Val Loss: {val_loss:.4f}")
        
        # Сохраняем чекпоинт
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': trainer.optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
        }, f"checkpoints/epoch_{epoch+1}.pt")
    
    print("\n✅ Обучение завершено!")
    print(f"💾 Лучшая модель сохранена в checkpoints/best_model.pt")

if __name__ == "__main__":
    main()