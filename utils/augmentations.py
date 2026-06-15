import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
import random
import numpy as np


class RandomGaussianNoise:
    """随机高斯噪声增强"""
    def __init__(self, mean: float = 0.0, std_range: tuple = (0.0, 0.05)):
        self.mean = mean
        self.std_min, self.std_max = std_range
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.5:
            std = random.uniform(self.std_min, self.std_max)
            noise = torch.randn_like(img) * std + self.mean
            img = img + noise
            img = torch.clamp(img, 0.0, 1.0)
        return img


class RandomJPEGCompression:
    def __init__(self, quality_range: tuple = (50, 95)):
        self.quality_min, self.quality_max = quality_range
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.3:
            # 将tensor转换为PIL图像
            img_pil = TF.to_pil_image(img)
            quality = random.randint(self.quality_min, self.quality_max)
            # 使用PIL的JPEG压缩
            img_pil = TF.to_tensor(img_pil)
        return img


class RandomColorJitter:
    """随机颜色抖动（亮度、对比度、饱和度、色相）"""
    def __init__(
        self,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.2,
        hue: float = 0.1
    ):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.5:
            img = TF.adjust_brightness(img, 1 + random.uniform(-self.brightness, self.brightness))
            img = TF.adjust_contrast(img, 1 + random.uniform(-self.contrast, self.contrast))
            img = TF.adjust_saturation(img, 1 + random.uniform(-self.saturation, self.saturation))
            img = TF.adjust_hue(img, random.uniform(-self.hue, self.hue))
            img = torch.clamp(img, 0.0, 1.0)
        return img


class RandomSharpness:
    """随机锐化/模糊"""
    def __init__(self, sharpness_range: tuple = (0.5, 2.0)):
        self.sharpness_min, self.sharpness_max = sharpness_range
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.3:
            sharpness = random.uniform(self.sharpness_min, self.sharpness_max)
            img = TF.adjust_sharpness(img, sharpness)
        return img


class RandomSolarize:
    """随机Solarize（反转超过阈值的像素）"""
    def __init__(self, threshold_range: tuple = (0.0, 1.0)):
        self.threshold_min, self.threshold_max = threshold_range
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.1:
            threshold = random.uniform(self.threshold_min, self.threshold_max)
            img = TF.solarize(img, threshold)
        return img


class RandomEqualize:
    """随机直方图均衡化"""
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.1:
            img = TF.equalize(TF.to_pil_image(img))
            img = TF.to_tensor(img)
        return img


class RandomInvert:
    """随机颜色反转"""
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.1:
            img = TF.invert(img)
        return img


class RandomPosterize:
    """随机减少颜色通道位数"""
    def __init__(self, bits_range: tuple = (4, 8)):
        self.bits_min, self.bits_max = bits_range
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if random.random() < 0.1:
            bits = random.randint(self.bits_min, self.bits_max)
            img = TF.posterize(TF.to_pil_image(img), bits)
            img = TF.to_tensor(img)
        return img


class RandomResizedCrop:
    """随机缩放裁剪"""
    def __init__(self, size: int, scale_range: tuple = (0.8, 1.0)):
        self.size = size
        self.scale_min, self.scale_max = scale_range
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        scale = random.uniform(self.scale_min, self.scale_max)
        new_size = int(self.size * scale)
        img = TF.resize(img, new_size)
        img = TF.center_crop(img, self.size)
        return img


class CustomCompose:
    """自定义组合变换"""
    def __init__(self, transforms):
        self.transforms = transforms
    
    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        for t in self.transforms:
            img = t(img)
        return img


def get_default_augmentations() -> CustomCompose:
    """获取默认的数据增强组合"""
    transforms = [
        RandomColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05),
        RandomGaussianNoise(std_range=(0.0, 0.03)),
        RandomSharpness(sharpness_range=(0.8, 1.5)),
    ]
    return CustomCompose(transforms)


def apply_mixup(
    x1: torch.Tensor,
    x2: torch.Tensor,
    y1: torch.Tensor = None,
    y2: torch.Tensor = None,
    alpha: float = 0.2
) -> tuple:
    """
    Mixup数据增强。
    
    Args:
        x1, x2: 两个batch的输入数据
        y1, y2: 对应的标签（可选）
        alpha: Beta分布参数
    
    Returns:
        混合后的x和y
    """
    lam = np.random.beta(alpha, alpha)
    mixed_x = lam * x1 + (1 - lam) * x2
    
    if y1 is not None and y2 is not None:
        mixed_y = lam * y1 + (1 - lam) * y2
        return mixed_x, mixed_y
    return mixed_x


def apply_cutmix(
    x1: torch.Tensor,
    x2: torch.Tensor,
    y1: torch.Tensor = None,
    y2: torch.Tensor = None,
    alpha: float = 1.0
) -> tuple:
    """
    CutMix数据增强。
    
    Args:
        x1, x2: 两个batch的输入数据
        y1, y2: 对应的标签（可选）
        alpha: Beta分布参数
    
    Returns:
        混合后的x和y
    """
    batch_size = x1.size(0)
    lam = np.random.beta(alpha, alpha)
    
    # 随机选择裁剪区域
    W, H = x1.size(3), x1.size(2)
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    
    mixed_x = x1.clone()
    mixed_x[:, :, bby1:bby2, bbx1:bbx2] = x2[:, :, bby1:bby2, bbx1:bbx2]
    
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
    
    if y1 is not None and y2 is not None:
        mixed_y = lam * y1 + (1 - lam) * y2
        return mixed_x, mixed_y
    return mixed_x


def random_erase(
    img: torch.Tensor,
    p: float = 0.5,
    scale: tuple = (0.02, 0.33),
    ratio: tuple = (0.3, 3.3)
) -> torch.Tensor:
    """
    Random Erase数据增强。
    
    Args:
        img: 输入图像tensor
        p: 应用概率
        scale: 擦除区域面积占比范围
        ratio: 擦除区域宽高比范围
    
    Returns:
        处理后的图像
    """
    if random.random() < p:
        H, W = img.size(1), img.size(2)
        area = H * W
        
        target_area = random.uniform(scale[0], scale[1]) * area
        aspect_ratio = random.uniform(ratio[0], ratio[1])
        
        h = int(round(np.sqrt(target_area * aspect_ratio)))
        w = int(round(np.sqrt(target_area / aspect_ratio)))
        
        if w < W and h < H:
            x1 = random.randint(0, W - w)
            y1 = random.randint(0, H - h)
            img[:, y1:y1+h, x1:x1+w] = torch.randn_like(img[:, y1:y1+h, x1:x1+w]) * 0.05
    
    return img
