import re
import matplotlib.pyplot as plt
import numpy as np

def extract_loss_data(file_path):
    steps = []
    losses = []
    with open(file_path, 'r') as f:
        for line in f:
            match = re.search(r'Step:\s*(\d+),\s*Loss\s*\(unet0\):\s*([\d.]+)', line)
            if match:
                step = int(match.group(1))
                loss = float(match.group(2))
                steps.append(step)
                losses.append(loss)
    return steps, losses

def smooth_data(data, window_size=50):
    """使用移动平均平滑数据"""
    if len(data) < window_size:
        return data
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

def smooth_steps(steps, window_size=50):
    """对应平滑后的数据，调整步数"""
    if len(steps) < window_size:
        return steps
    # 计算平滑后的数据长度
    smoothed_length = len(steps) - window_size + 1
    # 取中间位置的步数
    start_idx = window_size // 2
    end_idx = start_idx + smoothed_length
    return steps[start_idx:end_idx]

log_file1 = '/root/autodl-tmp/DiffUIR/ckpt_universal/diffuir_30w_change2/training_log.txt'
log_file2 = '/root/autodl-tmp/DiffUIR/training_log.txt'

steps1, losses1 = extract_loss_data(log_file1)
steps2, losses2 = extract_loss_data(log_file2)

# 限制步数为44416
max_steps = 44416
steps1 = [step for step in steps1 if step <= max_steps]
losses1 = losses1[:len(steps1)]
steps2 = [step for step in steps2 if step <= max_steps]
losses2 = losses2[:len(steps2)]

# 平滑处理
window_size = 50  # 平滑窗口大小
smooth_steps1 = smooth_steps(steps1, window_size)
smooth_losses1 = smooth_data(losses1, window_size)
smooth_steps2 = smooth_steps(steps2, window_size)
smooth_losses2 = smooth_data(losses2, window_size)

plt.figure(figsize=(12, 6))
plt.plot(smooth_steps1, smooth_losses1, label='diffuir (smoothed)', alpha=0.7)
plt.plot(smooth_steps2, smooth_losses2, label='diffuir(5e-7, 0.985) (smoothed)', alpha=0.7)
plt.xlabel('Step')
plt.ylabel('Loss (unet0)')
plt.title('Training Loss Comparison (Smoothed)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('/root/autodl-tmp/DiffUIR/loss_comparison_smoothed.png', dpi=300)
print(f'绘制完成！平滑后的损失对比图已保存为 loss_comparison_smoothed.png')
print(f'diffuir 训练步数: {len(steps1)}, 最终损失: {losses1[-1]:.4f}')
print(f'diffuir(5e-7, 0.985) 训练步数: {len(steps2)}, 最终损失: {losses2[-1]:.4f}')
