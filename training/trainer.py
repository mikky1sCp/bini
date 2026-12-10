import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import math
import yaml

class Trainer:
    def __init__(self, model, train_config_path="configs/train_config.yaml"):
        with open(train_config_path) as f:
            self.cfg = yaml.safe_load(f)
        
        self.model = model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Gradient checkpointing
        for layer in self.model.layers:
            layer.gradient_checkpointing = self.cfg.get('gradient_checkpointing', True)
        
        # Optimizer с раздельным weight decay
        decay_params = [p for n, p in model.named_parameters() 
                       if 'norm' not in n and 'emb' not in n]
        no_decay_params = [p for n, p in model.named_parameters() 
                          if 'norm' in n or 'emb' in n]
        
        self.optimizer = torch.optim.AdamW([
            {'params': decay_params, 'weight_decay': self.cfg['weight_decay']},
            {'params': no_decay_params, 'weight_decay': 0.0},
        ], lr=self.cfg['lr_max'], betas=tuple(self.cfg['betas']))
        
        # Mixed precision
        self.scaler = torch.amp.GradScaler('cuda')
        self.use_amp = self.device.type == 'cuda'
        
        self.global_step = 0
        self.best_val_loss = float('inf')
    
    def cosine_lr_schedule(self, step):
        warmup = self.cfg['warmup_steps']
        max_steps = self.cfg['max_steps']
        lr_max = self.cfg['lr_max']
        lr_min = self.cfg['lr_min']
        
        if step < warmup:
            return lr_max * step / warmup
        progress = (step - warmup) / (max_steps - warmup)
        return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress))
    
    def train_epoch(self, train_loader):
        self.model.train()
        self.optimizer.zero_grad()
        
        pbar = tqdm(train_loader, desc="Training")
        for batch in pbar:
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Mixed precision forward
            with torch.amp.autocast('cuda', enabled=self.use_amp):
                logits, loss = self.model(input_ids, labels)
                loss = loss / self.cfg['grad_accum']
            
            # Backward
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            self.global_step += 1
            
            # Optimizer step
            if self.global_step % self.cfg['grad_accum'] == 0:
                # Update learning rate
                lr = self.cosine_lr_schedule(self.global_step // self.cfg['grad_accum'])
                for pg in self.optimizer.param_groups:
                    pg['lr'] = lr
                
                # Gradient clipping
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.cfg['grad_clip']
                )
                
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
            
            # Logging
            if self.global_step % 10 == 0:
                pbar.set_postfix({
                    'loss': f'{loss.item() * self.cfg["grad_accum"]:.4f}',
                    'lr': f'{lr:.2e}'
                })
            
            if self.global_step >= self.cfg['max_steps'] * self.cfg['grad_accum']:
                break
        
        return loss.item() * self.cfg['grad_accum']
    
    def validate(self, val_loader):
        self.model.eval()
        total_loss = 0
        count = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    logits, loss = self.model(input_ids, labels)
                
                total_loss += loss.item()
                count += 1
        
        avg_loss = total_loss / count
        print(f"✅ Validation loss: {avg_loss:.4f}")
        
        # Save best model
        if avg_loss < self.best_val_loss:
            self.best_val_loss = avg_loss
            torch.save(self.model.state_dict(), "checkpoints/best_model.pt")
            print(f"💾 Saved best model (loss: {avg_loss:.4f})")
        
        return avg_loss