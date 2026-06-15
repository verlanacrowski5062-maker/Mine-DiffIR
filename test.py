import os
import logging

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import sys
import argparse
from data import create_dataset
from data.universal_dataset import AlignedDataset_all
from src.model import (ResidualDiffusion,Trainer, Unet, UnetRes,set_seed)

# 配置日志
logging.basicConfig(
    filename='test.log',
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def parsr_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", type=str, default='/root/autodl-tmp/Mine-DiffIR/Datasets/test')
    parser.add_argument("--phase", type=str, default='test')
    parser.add_argument("--max_dataset_size", type=int, default=float("inf"))
    parser.add_argument('--load_size', type=int, default=256, help='scale images to this size') #568
    parser.add_argument('--crop_size', type=int, default=256, help='then crop to this size')
    parser.add_argument('--direction', type=str, default='AtoB', help='AtoB or BtoA')
    parser.add_argument('--preprocess', type=str, default='none',
                        help='scaling and cropping of images at load time [resize_and_crop | crop | scale_width | scale_width_and_crop | none]')
    parser.add_argument('--no_flip', type=bool, default=True,
                        help='if specified, do not flip the images for data augmentation')
    parser.add_argument("--bsize", type=int, default=2)

    opt = parser.parse_args()
    return opt

def main():
    sys.stdout.flush()
    set_seed(10)

    # save_and_sample_every = 1000
    save_and_sample_every = 50
    if len(sys.argv) > 1:
        sampling_timesteps = int(sys.argv[1])
    else:
        sampling_timesteps = 5
    # train_num_steps = 100000
    train_num_steps = 30000

    condition = True

    train_batch_size = 16
    num_samples = 1
    image_size = 256


    opt = parsr_args()

    results_folder = "./ckpt_universal/"

    # 记录测试配置信息
    logger.info("====================================")
    logger.info("开始测试")
    logger.info(f"测试数据文件夹: {opt.dataroot}")
    logger.info(f"模型文件夹: {results_folder}")
    logger.info(f"任务类型: light")
    logger.info(f"批量大小: {train_batch_size}")
    logger.info(f"图像大小: {image_size}x{image_size}")
    logger.info(f"采样时间步: {sampling_timesteps}")
    logger.info("====================================")

    dataset = AlignedDataset_all(opt, image_size, augment_flip=False, equalizeHist=True, crop_patch=False, generation=False, task='dust')
    num_unet = 1
    objective = 'pred_res'
    test_res_or_noise = "res"
    sampling_timesteps = 3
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
        amp=False,                        # turn on mixed precision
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
        logger.info("加载模型: 400000")
        trainer.load(400000)
        output_folder = './output/train_results/'
        logger.info(f"设置输出文件夹: {output_folder}")
        trainer.set_results_folder(output_folder)
        logger.info("开始测试...")
        trainer.test(last=True)
        logger.info("测试完成")
        logger.info("====================================")

if __name__ == '__main__':
    main()
