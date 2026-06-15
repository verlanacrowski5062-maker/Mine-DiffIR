import math
from typing import Optional

import torch
from torch.optim.lr_scheduler import _LRScheduler


class CosineAnnealingWarmupRestarts(_LRScheduler):
    """
    Cosine annealing with warmup and restarts.
    学习率先线性warmup，然后余弦退火，最后周期性重启。
    
    Args:
        optimizer: 优化器
        first_cycle_steps: 第一个周期的步数
        cycle_mult: 周期增长倍数
        max_lr: 最大学习率
        min_lr: 最小学习率
        warmup_steps: warmup步数
        gamma: 每个周期的学习率衰减因子
    """
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        first_cycle_steps: int,
        cycle_mult: float = 1.0,
        max_lr: float = 1e-3,
        min_lr: float = 1e-6,
        warmup_steps: int = 0,
        gamma: float = 1.0,
        last_epoch: int = -1
    ):
        self.first_cycle_steps = first_cycle_steps
        self.cycle_mult = cycle_mult
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.gamma = gamma
        
        self.cycle_steps = first_cycle_steps
        self.cycle = 0
        self.step_in_cycle = last_epoch
        
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.step_in_cycle < self.warmup_steps:
            # Warmup阶段：线性增长
            progress = self.step_in_cycle / self.warmup_steps
            return [self.min_lr + (self.max_lr - self.min_lr) * progress for _ in self.optimizer.param_groups]
        
        # 余弦退火阶段
        progress = (self.step_in_cycle - self.warmup_steps) / (self.cycle_steps - self.warmup_steps)
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        lr = self.min_lr + (self.max_lr * (self.gamma ** self.cycle) - self.min_lr) * cosine_decay
        
        return [lr for _ in self.optimizer.param_groups]
    
    def step(self, epoch: Optional[int] = None):
        if epoch is None:
            epoch = self.last_epoch + 1
            self.step_in_cycle = self.step_in_cycle + 1
            
            if self.step_in_cycle >= self.cycle_steps:
                self.cycle += 1
                self.step_in_cycle = self.step_in_cycle - self.cycle_steps
                self.cycle_steps = int(self.cycle_steps * self.cycle_mult)
        else:
            if epoch >= self.first_cycle_steps:
                if self.cycle_mult == 1.0:
                    self.step_in_cycle = epoch % self.first_cycle_steps
                    self.cycle = epoch // self.first_cycle_steps
                else:
                    n = int(math.log((epoch / self.first_cycle_steps) * (self.cycle_mult - 1) + 1) / math.log(self.cycle_mult))
                    self.cycle = n
                    self.step_in_cycle = epoch - int(self.first_cycle_steps * (self.cycle_mult ** n - 1) / (self.cycle_mult - 1))
                    self.cycle_steps = self.first_cycle_steps * (self.cycle_mult ** n)
            else:
                self.cycle_steps = self.first_cycle_steps
                self.step_in_cycle = epoch
        
        self.last_epoch = math.floor(epoch)
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group['lr'] = lr


class LinearWarmupCosineAnnealing(_LRScheduler):
    """
    先线性warmup，然后余弦退火到min_lr。
    
    Args:
        optimizer: 优化器
        warmup_steps: warmup步数
        total_steps: 总步数
        max_lr: 最大学习率（warmup后达到）
        min_lr: 最小学习率
    """
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        max_lr: float = 1e-3,
        min_lr: float = 1e-6,
        last_epoch: int = -1
    ):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.max_lr = max_lr
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            # Warmup阶段
            progress = self.last_epoch / self.warmup_steps
            return [self.min_lr + (self.max_lr - self.min_lr) * progress for _ in self.optimizer.param_groups]
        
        # 余弦退火阶段
        progress = (self.last_epoch - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        lr = self.min_lr + (self.max_lr - self.min_lr) * cosine_decay
        
        return [lr for _ in self.optimizer.param_groups]


class PolynomialDecay(_LRScheduler):
    """
    多项式衰减学习率调度器。
    
    Args:
        optimizer: 优化器
        total_steps: 总步数
        max_lr: 初始学习率
        min_lr: 最小学习率
        power: 多项式指数
    """
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_steps: int,
        max_lr: float = 1e-3,
        min_lr: float = 1e-6,
        power: float = 1.0,
        last_epoch: int = -1
    ):
        self.total_steps = total_steps
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.power = power
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        progress = self.last_epoch / self.total_steps
        lr = self.min_lr + (self.max_lr - self.min_lr) * ((1 - progress) ** self.power)
        return [lr for _ in self.optimizer.param_groups]


def get_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str,
    **kwargs
) -> _LRScheduler:
    """
    获取学习率调度器。
    
    Args:
        optimizer: 优化器
        scheduler_type: 调度器类型 ('cosine_warmup', 'cosine_warmup_restarts', 'polynomial')
        **kwargs: 调度器参数
    
    Returns:
        学习率调度器实例
    """
    if scheduler_type == 'cosine_warmup':
        return LinearWarmupCosineAnnealing(optimizer, **kwargs)
    elif scheduler_type == 'cosine_warmup_restarts':
        return CosineAnnealingWarmupRestarts(optimizer, **kwargs)
    elif scheduler_type == 'polynomial':
        return PolynomialDecay(optimizer, **kwargs)
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")
