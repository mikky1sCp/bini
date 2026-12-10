import torch
import torch.nn as nn
import os
import json
from typing import Dict, Any
import logging

def setup_logging(log_dir: str = "logs"):
    """Настройка логирования"""
    os.makedirs(log_dir, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f"{log_dir}/training.log"),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step: int,
    train_loss: float,
    val_loss: float,
    checkpoint_dir: str = "checkpoints"
):
    """Сохранение чекпоинта"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'step': step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'val_loss': val_loss,
    }
    
    # Сохраняем последний чекпоинт
    torch.save(checkpoint, f"{checkpoint_dir}/last.pt")
    
    # Сохраняем чекпоинт по эпохе
    torch.save(checkpoint, f"{checkpoint_dir}/epoch_{epoch+1}.pt")
    
    logging.info(f"💾 Checkpoint saved at epoch {epoch+1}")

def load_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    checkpoint_path: str = "checkpoints/last.pt"
) -> Dict[str, Any]:
    """Загрузка чекпоинта"""
    if not os.path.exists(checkpoint_path):
        logging.warning(f"Checkpoint not found: {checkpoint_path}")
        return {}
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    logging.info(f"✅ Loaded checkpoint from {checkpoint_path}")
    return checkpoint

def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Подсчет параметров модели"""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())

def get_lr(optimizer: torch.optim.Optimizer) -> float:
    """Получение текущего learning rate"""
    for param_group in optimizer.param_groups:
        return param_group['lr']
    return 0.0

class MetricsTracker:
    """Трекер метрик обучения"""
    
    def __init__(self):
        self.metrics = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': [],
            'step': []
        }
    
    def update(self, step: int, train_loss: float, val_loss: float = None, lr: float = None):
        """Обновление метрик"""
        self.metrics['step'].append(step)
        self.metrics['train_loss'].append(train_loss)
        
        if val_loss is not None:
            self.metrics['val_loss'].append(val_loss)
        
        if lr is not None:
            self.metrics['learning_rate'].append(lr)
    
    def save(self, filepath: str = "logs/metrics.json"):
        """Сохранение метрик в файл"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.metrics, f, indent=2)
    
    def get_best_val_loss(self) -> float:
        """Получение лучшей validation loss"""
        if not self.metrics['val_loss']:
            return float('inf')
        return min(self.metrics['val_loss'])

def set_seed(seed: int = 42):
    """Установка random seed для воспроизводимости"""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Для воспроизводимости на CUDA
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    logging.info(f"🎲 Random seed set to {seed}")