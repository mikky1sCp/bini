import re
from typing import List, Dict

class TextPreprocessor:
    """Препроцессинг текста для улучшения качества данных"""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Базовая очистка текста"""
        # Убираем лишние пробелы
        text = re.sub(r'\s+', ' ', text)
        # Убираем специальные символы, но оставляем знаки препинания
        text = re.sub(r'[^\w\s.,!?;:()\-\'\"]', ' ', text)
        return text.strip()
    
    @staticmethod
    def normalize_whitespace(text: str) -> str:
        """Нормализация пробелов и переносов строк"""
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' {2,}', ' ', text)
        return text.strip()
    
    @staticmethod
    def truncate_text(text: str, max_length: int = 512) -> str:
        """Обрезка текста до максимальной длины"""
        if len(text) <= max_length:
            return text
        return text[:max_length]
    
    @staticmethod
    def format_math_solution(solution: str) -> str:
        """Форматирование математических решений"""
        # Заменяем #### на понятный ответ
        solution = solution.replace('####', 'Ответ:')
        # Добавляем переносы строк для читаемости
        solution = solution.replace('. ', '.\n')
        return solution
    
    @staticmethod
    def filter_quality(text: str, min_length: int = 50, max_length: int = 2000) -> bool:
        """Фильтрация по качеству"""
        if len(text) < min_length:
            return False
        if len(text) > max_length:
            return False
        # Проверяем наличие осмысленного текста
        if len(re.findall(r'\w+', text)) < 10:
            return False
        return True

class ConversationFormatter:
    """Форматирование диалогов"""
    
    @staticmethod
    def format_messages(messages: List[Dict[str, str]]) -> str:
        """Форматирование списка сообщений в текст"""
        formatted = []
        for msg in messages:
            role = msg.get('role', 'user')
            content = msg.get('content', '')
            
            if role == 'user':
                formatted.append(f"Пользователь: {content}")
            elif role == 'assistant':
                formatted.append(f"Ассистент: {content}")
            elif role == 'system':
                formatted.append(f"Система: {content}")
        
        return '\n'.join(formatted)
    
    @staticmethod
    def extract_response(full_text: str, role: str = 'Ассистент') -> str:
        """Извлечение ответа из полного текста"""
        pattern = f"{role}:\\s*(.+?)(?=\\n(?:Пользователь|Система):|$)"
        match = re.search(pattern, full_text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return full_text

class DataAugmentor:
    """Аугментация данных для улучшения обобщения"""
    
    @staticmethod
    def paraphrase_instruction(instruction: str) -> str:
        """Простая парафраза инструкций"""
        paraphrases = {
            "Реши": "Рассчитай",
            "Объясни": "Опиши",
            "Напиши": "Создай",
            "Переведи": "Преобразуй",
        }
        
        for old, new in paraphrases.items():
            if instruction.startswith(old):
                return instruction.replace(old, new, 1)
        
        return instruction
    
    @staticmethod
    def add_variations(text: str) -> List[str]:
        """Создание вариаций текста"""
        variations = [text]
        
        # Добавляем вариации с разными окончаниями
        if text.endswith('.'):
            variations.append(text[:-1] + '!')
            variations.append(text[:-1] + '?')
        
        return variations