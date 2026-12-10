import os
import sys
from datasets import load_dataset

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.datasets import MultiTaskDataset
from data.preprocessing import TextPreprocessor

def prepare_datasets():
    """Подготовка всех датасетов"""
    
    print("=" * 60)
    print("📊 Подготовка датасетов")
    print("=" * 60)
    
    # Создаем директорию для данных
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    
    # Инициализация
    dataset_builder = MultiTaskDataset()
    preprocessor = TextPreprocessor()
    
    # Загружаем все датасеты
    print("\n📥 Загрузка датасетов...")
    combined_dataset = dataset_builder.load_all_datasets()
    
    # Препроцессинг
    print("\n🔧 Препроцессинг...")
    
    def preprocess_example(example):
        text = example["text"]
        
        # Базовая очистка
        text = preprocessor.clean_text(text)
        text = preprocessor.normalize_whitespace(text)
        
        # Фильтрация по качеству
        if not preprocessor.filter_quality(text):
            return None
        
        return {"text": text}
    
    processed_dataset = combined_dataset.map(
        preprocess_example,
        remove_columns=combined_dataset.column_names
    )
    
    # Удаляем None значения
    processed_dataset = processed_dataset.filter(lambda x: x is not None)
    
    print(f"\n✅ Обработано {len(processed_dataset)} примеров")
    
    # Сохраняем
    print("\n💾 Сохранение...")
    processed_dataset.save_to_disk("data/processed/combined_dataset")
    
    # Статистика
    print("\n📈 Статистика:")
    print(f"   Всего примеров: {len(processed_dataset)}")
    print(f"   Средняя длина: {sum(len(x['text']) for x in processed_dataset) / len(processed_dataset):.0f} символов")
    
    print("\n✅ Подготовка данных завершена!")

if __name__ == "__main__":
    prepare_datasets()