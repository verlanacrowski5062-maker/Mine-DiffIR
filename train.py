import os

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import sys
import argparse
import math
import time
import importlib
from collections import defaultdict
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from torchvision import utils
from torch.optim.lr_scheduler import CosineAnnealingLR

from data import create_dataset
from data.universal_dataset import AlignedDataset_all
from src.model import (ResidualDiffusion, Trainer, Unet, UnetRes, set_seed, tensor2img)

# 导入自定义工具函数
from utils.training_utils import (
    setup_seed,
    get_grad_norm,
    LossMeter,
    save_checkpoint,
    log_memory_usage,
    Timer,
    enhanced_train  # 导入增强训练函数
)
from utils.lr_schedulers import LinearWarmupCosineAnnealing

metric_module = importlib.import_module('metrics')


def parsr_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", type=str, default='/root/autodl-tmp/Mine-DiffIR/Datasets/train')
    parser.add_argument("--phase", type=str, default='train')
    parser.add_argument("--max_dataset_size", type=int, default=float("inf"))
    parser.add_argument('--load_size', type=int, default=268, help='scale images to this size')
    parser.add_argument('--crop_size', type=int, default=256, help='then crop to this size')
    parser.add_argument('--direction', type=str, default='AtoB', help='AtoB or BtoA')
    parser.add_argument('--preprocess', type=str, default='crop',
                        help='scaling and cropping of images at load time [resize_and_crop | crop | scale_width | scale_width_and_crop | none]')
    parser.add_argument('--no_flip', action='store_true',
                        help='if specified, do not flip the images for data augmentation')
    parser.add_argument("--bsize", type=int, default=2)
    parser.add_argument("--task", type=str, default='dust', help="Task to train: dust, fog, light, rain, etc.")

    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--use_warmup", action='store_true', default=True, help="Use learning rate warmup")
    parser.add_argument("--warmup_steps", type=int, default=5000, help="Number of warmup steps")
    parser.add_argument("--use_grad_clip", action='store_true', default=True, help="Use gradient clipping")
    parser.add_argument("--grad_clip_value", type=float, default=1.0, help="Gradient clipping value")
    parser.add_argument("--use_ema", action='store_true', default=True, help="Use EMA")

    opt = parser.parse_args()
    return opt


def main():
    sys.stdout.flush()
    
    opt = parsr_args()
    
    setup_seed(opt.seed)
    print(f"[INFO] Random seed set to: {opt.seed}")

    save_and_sample_every = 1000
    if len(sys.argv) > 1:
        sampling_timesteps = int(sys.argv[1])
    else:
        sampling_timesteps = 50  

    num_samples = 1
    sum_scale = 0.01
    image_size = 256
    condition = True

    results_folder = "./ckpt_universal/"

    if 'universal' in results_folder:
        dataset_dust = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True,
                                          generation=False, task='dust')
        dataset_fog = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True,
                                         generation=False, task='fog')
        dataset_light = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True,
                                           generation=False, task='light')
        dataset_rain = AlignedDataset_all(opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True,
                                          generation=False, task='rain')

        dataset = [dataset_dust, dataset_fog, dataset_light, dataset_rain]

        num_unet = 1
        objective = 'pred_res'
        test_res_or_noise = "res"
        train_num_steps = 400000
        train_batch_size = 64
        sum_scale = 0.01
        delta_end = 1.8e-3

    model = UnetRes(
        dim=64,
        dim_mults=(1, 2, 4, 8),
        num_unet=num_unet,
        condition=condition,
        objective=objective,
        test_res_or_noise=test_res_or_noise
    )

    # OptiNoise-DDPM: 使用cosine噪声调度
    diffusion = ResidualDiffusion(
        model,
        image_size=image_size,
        timesteps=1000,
        delta_end=delta_end,
        sampling_timesteps=sampling_timesteps,
        objective=objective,
        loss_type='l1',
        condition=condition,
        sum_scale=sum_scale,
        test_res_or_noise=test_res_or_noise,
    )

    trainer = Trainer(
        diffusion,
        dataset,
        opt,
        train_batch_size=train_batch_size,
        num_samples=num_samples,
        train_lr=5e-5,
        train_num_steps=train_num_steps,
        gradient_accumulate_every=2,
        ema_decay=0.985,
        amp=False,
        convert_image_to="RGB",
        results_folder=results_folder,
        condition=condition,
        save_and_sample_every=save_and_sample_every,
        num_unet=num_unet,
    )

    #  Cosine Annealing with Warmup
    if opt.use_warmup:
        scheduler = LinearWarmupCosineAnnealing(
            trainer.opt0,
            warmup_steps=opt.warmup_steps,
            total_steps=train_num_steps,
            max_lr=5e-5,
            min_lr=5e-7
        )
        trainer.scheduler = scheduler
        print(f"[INFO] Using LinearWarmupCosineAnnealing scheduler")
        print(f"[INFO] Warmup steps: {opt.warmup_steps}, Total steps: {train_num_steps}")

    # 损失平滑计显示
    loss_meter = LossMeter(window_size=100)
    
    # 计时器
    epoch_timer = Timer()
    total_timer = Timer()
    total_timer.start()

    # 加载预训练模型
    trainer.load(30000)
    
    # 梯度范数监控
    print(f"[INFO] Gradient clipping: {'Enabled' if opt.use_grad_clip else 'Disabled'}")
    if opt.use_grad_clip:
        print(f"[INFO] Gradient clip value: {opt.grad_clip_value}")

    # train with enhanced features
    print("\n" + "=" * 80)
    print("Starting training with enhanced features...")
    print("=" * 80)
    
    # 自定义训练循环
    enhanced_train(trainer, loss_meter, epoch_timer, opt)
    
    total_time = total_timer.stop()
    print(f"\n[INFO] Total training time: {total_time:.2f} seconds")

    # 训练完成后进行测试（已注释）
    # print("\n" + "=" * 80)
    # print("训练完成，开始测试...")
    # print("=" * 80)
    
    # trainer.set_results_folder('./result/train_final/')
    # custom_test(trainer, last=True)


def custom_test(trainer, last=True):
    """自定义测试函数，按文件夹显示进度和速度"""
    trainer.ema.ema_model.init()
    trainer.ema.to(trainer.device)
    
    print("=" * 80)
    print("测试开始")
    print("=" * 80)
    
    if trainer.condition:
        trainer.ema.ema_model.eval()
        loader = DataLoader(
            dataset=trainer.sample_dataset,
            batch_size=1)
        
        opt_metric = {
            'psnr': {
                'type': 'calculate_psnr',
                'crop_border': 0,
                'test_y_channel': True
            },
            'ssim': {
                'type': 'calculate_ssim',
                'crop_border': 0,
                'test_y_channel': True
            }
        }
        metric_results = {
            metric: 0
            for metric in opt_metric.keys()
        }
        
        folder_data = defaultdict(list)
        print("\n正在收集数据...")
        for items in loader:
            file_ = items["A_paths"][0]
            file_name = file_.split('/')[-4]
            folder_data[file_name].append(items)
        
        folders = sorted(folder_data.keys())
        total_images = sum(len(imgs) for imgs in folder_data.values())
        
        print(f"\n共 {len(folders)} 个文件夹，{total_images} 张图像")
        print("=" * 80)
        
        cnt = 0
        total_start_time = time.time()
        folder_stats = []
        
        for folder_idx, folder_name in enumerate(folders, 1):
            items_list = folder_data[folder_name]
            folder_start_time = time.time()
            folder_cnt = 0
            
            print(f"\n[{folder_idx}/{len(folders)}] 处理文件夹: {folder_name}")
            print(f"  图像数量: {len(items_list)} 张")
            
            pbar = tqdm(items_list, desc=f"  进度", unit="张", leave=True)
            for items in pbar:
                file_ = items["A_paths"][0]
                
                with torch.no_grad():
                    batches = trainer.num_samples
                    
                    data = items
                    x_input_sample = data["adap"].to(trainer.device)
                    gt = data["gt"].to(trainer.device)

                    use_dpm_solver = True
                    all_images_list = list(trainer.ema.ema_model.sample(
                            x_input_sample, batch_size=batches, last=last, task=file_, use_dpm_solver=use_dpm_solver))
                
                all_images_list = [all_images_list[-1]]
                all_images = torch.cat(all_images_list, dim=0)
 
                if last:
                    nrow = int(math.sqrt(trainer.num_samples))
                else:
                    nrow = all_images.shape[0]
                save_path = str(trainer.results_folder / folder_name)
                os.makedirs(save_path, exist_ok=True)
                full_path = os.path.join(save_path, file_.split('/')[-1]).replace('_fake_B','')

                utils.save_image(all_images, full_path, nrow=nrow)
                
                sr_img = tensor2img(all_images, rgb2bgr=True)
                gt_img = tensor2img(gt, rgb2bgr=True)
                opt_metric_ = {
                    'psnr': {
                        'type': 'calculate_psnr',
                        'crop_border': 0,
                        'test_y_channel': True
                    },
                    'ssim': {
                        'type': 'calculate_ssim',
                        'crop_border': 0,
                        'test_y_channel': True
                    }
                }
                for name, opt_ in opt_metric_.items():
                    metric_type = opt_.pop('type')
                    metric_results[name] += getattr(metric_module, metric_type)(sr_img, gt_img, **opt_)
               
                cnt += 1
                folder_cnt += 1
                
                elapsed = time.time() - folder_start_time
                current_fps = folder_cnt / elapsed if elapsed > 0 else 0
                pbar.set_postfix({"FPS": f"{current_fps:.2f}"})
            
            folder_time = time.time() - folder_start_time
            folder_fps = len(items_list) / folder_time if folder_time > 0 else 0
            folder_stats.append({
                'name': folder_name,
                'count': len(items_list),
                'time': folder_time,
                'fps': folder_fps
            })
            print(f"  完成! 耗时: {folder_time:.2f}s, 平均速度: {folder_fps:.2f} FPS")
        
        total_time = time.time() - total_start_time
        total_fps = total_images / total_time if total_time > 0 else 0
        
        print("\n" + "=" * 80)
        print("各文件夹处理统计:")
        print("-" * 80)
        print(f"{'文件夹名称':<20} {'图像数':<10} {'耗时(s)':<10} {'速度(FPS)':<10}")
        print("-" * 80)
        for stat in folder_stats:
            print(f"{stat['name']:<20} {stat['count']:<10} {stat['time']:<10.2f} {stat['fps']:<10.2f}")
        print("=" * 80)
        
        current_metric = {}
        for metric in metric_results.keys():
            metric_results[metric] /= cnt
            current_metric[metric] = metric_results[metric]
        print(f"\n总统计:")
        print(f"  总耗时: {total_time:.2f}s")
        print(f"  总图像数: {total_images} 张")
        print(f"  平均速度: {total_fps:.2f} FPS")
        print(f"  平均 PSNR: {current_metric['psnr']:.6f}")
        print(f"  平均 SSIM: {current_metric['ssim']:.6f}")
        print("=" * 80)
    
    print("\n测试结束")


if __name__ == '__main__':
    main()
