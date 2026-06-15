import os

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import sys
import argparse
from data import create_dataset
from data.universal_dataset import AlignedDataset_all
from src.model import (ResidualDiffusion,Trainer, Unet, UnetRes,set_seed)


def parsr_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", type=str, default='', help='Path to input video file')
    parser.add_argument("--output_path", type=str, default='', help='Path to output video file')
    parser.add_argument("--phase", type=str, default='test')
    parser.add_argument('--load_size', type=int, default=256, help='scale images to this size')
    parser.add_argument('--crop_size', type=int, default=256, help='then crop to this size')
    parser.add_argument('--direction', type=str, default='AtoB', help='AtoB or BtoA')
    parser.add_argument('--preprocess', type=str, default='none',
                        help='scaling and cropping of images at load time [resize_and_crop | crop | scale_width | scale_width_and_crop | none]')
    parser.add_argument('--no_flip', type=bool, default=True,
                        help='if specified, do not flip the images for data augmentation')
    parser.add_argument("--bsize", type=int, default=16)
    parser.add_argument("--task", type=str, default='fog', help='Task type: light, rain, fog, etc.')

    opt = parser.parse_args()
    return opt

def main():
    sys.stdout.flush()
    set_seed(10)

    save_and_sample_every = 50
    if len(sys.argv) > 1:
        sampling_timesteps = int(sys.argv[1])
    else:
        sampling_timesteps = 3
    train_num_steps = 30000

    condition = True

    train_batch_size = 16
    num_samples = 1
    image_size = 256


    opt = parsr_args()

    results_folder = "./ckpt_universal/diffuir_40w-original/"

    # 创建一个空的数据集对象（仅用于初始化Trainer）
    dataset = None
    num_unet = 1
    objective = 'pred_res'
    test_res_or_noise = "res"
    sum_scale = 0.01
    ddim_sampling_eta = 0.
    delta_end = 1.8e-3

    model = UnetRes(
        dim=64,
        dim_mults=(1, 2, 4, 8),
        num_unet=num_unet,
        condition=condition,
        objective=objective,
        test_res_or_noise = test_res_or_noise
    )
    diffusion = ResidualDiffusion(
        model,
        image_size=image_size,
        timesteps=1000,           # number of steps
        delta_end = delta_end,
        sampling_timesteps=sampling_timesteps,
        ddim_sampling_eta=ddim_sampling_eta,
        objective=objective,
        loss_type='l1',            # L1 or L2
        condition=condition,
        sum_scale=sum_scale,
        test_res_or_noise = test_res_or_noise,
    )

    trainer = Trainer(
        diffusion,
        dataset,
        opt,
        train_batch_size=train_batch_size,
        num_samples=num_samples,
        train_lr=2e-4,
        train_num_steps=train_num_steps,         # total training steps
        gradient_accumulate_every=2,    # gradient accumulation steps
        ema_decay=0.995,                # exponential moving average decay
        amp=True,                        # turn on mixed precision
        convert_image_to="RGB",
        results_folder = results_folder,
        condition=condition,
        save_and_sample_every=save_and_sample_every,
        num_unet=num_unet,
    )

    # test
    if not trainer.accelerator.is_local_main_process:
        pass
    else:
        trainer.load(320000)
        trainer.set_results_folder('./result/video/')
        
        # 导入视频处理所需的库
        import cv2
        import torch
        import numpy as np
        from PIL import Image
        import torchvision.transforms as transforms
        import time
        
        # 打开视频文件
        cap = cv2.VideoCapture(opt.video_path)
        if not cap.isOpened():
            print(f"Error opening video file: {opt.video_path}")
            return
        
        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # 创建输出视频
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(opt.output_path, fourcc, fps, (original_width, original_height))
        
        # 预处理转换
        preprocess = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])
        
        print(f"Processing video: {opt.video_path}")
        print(f"Output video: {opt.output_path}")
        print(f"Video resolution: {original_width}x{original_height}")
        print(f"Model processing resolution: {image_size}x{image_size}")
        print(f"FPS: {fps}")
        print(f"Total frames: {total_frames}")
        print(f"Task: {opt.task}")
        
        frame_count = 0
        start_time = time.time()
        
        # 切换到评估模式
        trainer.ema.ema_model.eval()
        
        # 确保模型在正确的设备上
        device = trainer.device
        print(f"Using device: {device}")
        
        with torch.no_grad():
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 转换为RGB格式
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # 转换为PIL图像并预处理
                pil_image = Image.fromarray(frame_rgb)
                x_input_sample = preprocess(pil_image).unsqueeze(0).to(device)
                
                # 模型推理 - 与 test.py 保持一致的调用方式
                all_images_list = list(trainer.ema.ema_model.sample(
                    x_input_sample, batch_size=1, last=True, task=opt.task))
                
                # 获取处理后的图像
                processed_image = all_images_list[-1]
                
                # 转换为numpy数组
                processed_image = processed_image.squeeze(0).cpu().numpy()
                processed_image = (processed_image * 255).astype(np.uint8)
                processed_image = processed_image.transpose(1, 2, 0)
                
                # 调整回原始分辨率
                processed_image = cv2.resize(processed_image, (original_width, original_height))
                
                # 转换为BGR格式
                processed_image_bgr = cv2.cvtColor(processed_image, cv2.COLOR_RGB2BGR)
                
                # 写入输出视频
                out.write(processed_image_bgr)
                
                frame_count += 1
                if frame_count % 10 == 0:
                    elapsed = time.time() - start_time
                    fps_process = frame_count / elapsed
                    print(f"Processed {frame_count}/{total_frames} frames | {fps_process:.2f} FPS")
        
        # 释放资源
        cap.release()
        out.release()
        
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time
        print(f"Video processing completed.")
        print(f"Total frames: {frame_count}")
        print(f"Total time: {total_time:.2f} seconds")
        print(f"Average FPS: {avg_fps:.2f}")

if __name__ == '__main__':
    main()