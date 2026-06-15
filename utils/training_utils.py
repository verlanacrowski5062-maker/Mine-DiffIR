import torch
import torch.nn as nn
import numpy as np
import time
import os
from tqdm import tqdm


def setup_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_grad_norm(parameters, norm_type: float = 2.0) -> float:
    """计算梯度范数"""
    parameters = list(filter(lambda p: p.grad is not None, parameters))
    if len(parameters) == 0:
        return 0.0
    
    device = parameters[0].grad.device
    total_norm = torch.norm(
        torch.stack([torch.norm(p.grad.detach(), norm_type).to(device) for p in parameters]),
        norm_type
    )
    return total_norm.item()


class GradientScalerWithLogging(torch.cuda.amp.GradScaler):
    """带日志记录的梯度缩放器"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scale_history = []
    
    def step(self, optimizer, *args, **kwargs):
        current_scale = self.get_scale()
        self.scale_history.append(current_scale)
        return super().step(optimizer, *args, **kwargs)


class LossMeter:
    """损失计，用于平滑显示损失"""
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.losses = []
    
    def update(self, loss: float):
        self.losses.append(loss)
        if len(self.losses) > self.window_size:
            self.losses.pop(0)
    
    def get_avg(self) -> float:
        if len(self.losses) == 0:
            return 0.0
        return sum(self.losses) / len(self.losses)


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    loss: float,
    path: str,
    ema_model=None
):
    """保存模型检查点，包含EMA模型"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    if ema_model is not None:
        checkpoint['ema_state_dict'] = ema_model.state_dict()
    
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(checkpoint, path)


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer = None,
    scheduler=None
):
    """加载模型检查点"""
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    epoch = checkpoint.get('epoch', 0)
    loss = checkpoint.get('loss', float('inf'))
    
    return epoch, loss


def count_parameters(model: nn.Module) -> int:
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def log_memory_usage(tag: str = ""):
    """记录当前GPU内存使用情况"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / (1024 ** 3)
        cached = torch.cuda.memory_reserved() / (1024 ** 3)
        print(f"[{tag}] GPU Memory - Allocated: {allocated:.2f} GB, Cached: {cached:.2f} GB")


class Timer:
    """计时器，用于测量代码执行时间"""
    def __init__(self):
        self.start_time = None
        self.elapsed = 0.0
    
    def start(self):
        self.start_time = time.time()
    
    def stop(self):
        if self.start_time is not None:
            self.elapsed = time.time() - self.start_time
            self.start_time = None
        return self.elapsed
    
    def reset(self):
        self.start_time = None
        self.elapsed = 0.0


def enhanced_train(trainer, loss_meter, epoch_timer, opt):
    """
    增强版训练循环，集成多个tricks
    
    Args:
        trainer: Trainer对象
        loss_meter: LossMeter对象，用于平滑显示损失
        epoch_timer: Timer对象，用于计时
        opt: 参数配置对象
    
    功能包括：
        - 梯度裁剪
        - 学习率调度器更新
        - 损失平滑显示
        - 梯度范数监控
        - 详细日志记录
    """
    accelerator = trainer.accelerator
    device = trainer.device
    
    with tqdm(initial=trainer.step, total=trainer.train_num_steps, disable=not accelerator.is_main_process) as pbar:
        while trainer.step < trainer.train_num_steps:
            epoch_timer.start()
            total_loss = [0]
            
            for _ in range(trainer.gradient_accumulate_every):
                if trainer.condition:
                    batch1 = next(trainer.dl_dust)
                    batch2 = next(trainer.dl_fog)
                    batch3 = next(trainer.dl_light)
                    batch4 = next(trainer.dl_rain)
                    
                    data = {}
                    for k, v in batch1.items():
                        if 'path' in k:
                            data[k] = batch1[k] + batch2[k] + batch3[k] + batch4[k]
                        else:
                            data[k] = torch.cat([batch1[k], batch2[k], batch3[k], batch4[k]], dim=0)
                    gt = data["gt"].to(device)
                    cond_input = data["adap"].to(device)
                    task = data["A_paths"]
                    data = [gt, cond_input, task]
                else:
                    data = next(trainer.dl)
                    data = data[0] if isinstance(data, list) else data
                    data = data.to(device)

                with accelerator.autocast():
                    loss = trainer.model(data)
                    for i in range(trainer.num_unet):
                        loss[i] = loss[i] / trainer.gradient_accumulate_every
                        total_loss[i] = total_loss[i] + loss[i].item()

                for i in range(trainer.num_unet):
                    accelerator.backward(loss[i])

            # Trick: 梯度裁剪
            if opt.use_grad_clip:
                accelerator.clip_grad_norm_(trainer.model.parameters(), opt.grad_clip_value)

            accelerator.wait_for_everyone()

            trainer.opt0.step()
            trainer.opt0.zero_grad()

            # Trick: 更新学习率调度器
            if hasattr(trainer, 'scheduler') and trainer.scheduler is not None:
                trainer.scheduler.step()

            accelerator.wait_for_everyone()

            trainer.step += 1
            
            # 更新损失计
            loss_meter.update(total_loss[0])
            
            # 计算梯度范数（用于监控）
            grad_norm = get_grad_norm(trainer.model.parameters())

            if accelerator.is_main_process:
                trainer.ema.to(device)
                trainer.ema.update()

                if trainer.step != 0 and trainer.step % (trainer.save_and_sample_every * 10) == 0:
                    milestone = trainer.step // trainer.save_and_sample_every
                    trainer.save(trainer.step)
                
                # 记录更详细的日志
                current_lr = trainer.opt0.param_groups[0]['lr']
                trainer.logger.info(
                    f"Step: {trainer.step}, "
                    f"Loss: {total_loss[0]:.4f}, "
                    f"Smooth Loss: {loss_meter.get_avg():.4f}, "
                    f"LR: {current_lr:.6f}, "
                    f"Grad Norm: {grad_norm:.4f}"
                )
                
                pbar.set_description(
                    f'loss: {total_loss[0]:.4f} | '
                    f'smooth: {loss_meter.get_avg():.4f} | '
                    f'lr: {current_lr:.6f} | '
                    f'grad: {grad_norm:.4f}'
                )
            
            epoch_time = epoch_timer.stop()
            pbar.update(1)
