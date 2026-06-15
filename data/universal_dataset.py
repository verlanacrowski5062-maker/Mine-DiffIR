import os
from data.base_dataset import BaseDataset, get_params, get_transform
from data.image_folder import make_dataset, make_dataset_all, make_dataset_all_text, make_dataset_3, make_dataset_5, make_dataset_6, make_dataset_4, make_dataset_2
from PIL import Image
import numpy as np
import random
import torchvision.transforms.functional as TF
import torchvision.transforms as transforms
import Augmentor
import cv2

class AlignedDataset_all(BaseDataset):
    """A dataset class for paired image dataset."""

    def __init__(self, opt, image_size, augment_flip=True, equalizeHist=True, crop_patch=True, generation=False,
                 task=None):
        """Initialize this dataset class.

        Parameters:
            opt (Option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseDataset.__init__(self, opt)
        self.equalizeHist = equalizeHist
        self.augment_flip = augment_flip
        self.crop_patch = crop_patch
        self.generation = generation
        self.image_size = image_size
        self.opt = opt

        # if opt.phase == 'train':
        if opt.phase == 'train':
            # Dust 大类
            self.dir_A_dust_normal = os.path.join(opt.dataroot, 'Dust/train/dust')  # 退化图像 (dust)
            self.dir_B_dust_normal = os.path.join(opt.dataroot, 'Dust/train/clean')  # 正常图像 (clean)
            self.dir_A_dust_shake = os.path.join(opt.dataroot, 'Dust_Shake/train/dust')  # 退化图像 (dust)
            self.dir_B_dust_shake = os.path.join(opt.dataroot, 'Dust_Shake/train/clean')  # 摇晃干扰的正常图像 (clean)
            self.dir_A_dust_stain = os.path.join(opt.dataroot, 'Dust_Stain/train/dust')  # 退化图像 (dust)
            self.dir_B_dust_stain = os.path.join(opt.dataroot, 'Dust_Stain/train/clean')  # 污渍干扰的正常图像 (clean)

            # Fog 大类
            self.dir_A_fog_normal = os.path.join(opt.dataroot, 'Fog/train/foggy')  # 退化图像 (foggy)
            self.dir_B_fog_normal = os.path.join(opt.dataroot, 'Fog/train/clear')  # 正常图像 (clear)
            self.dir_A_fog_shake = os.path.join(opt.dataroot, 'Fog_Shake/train/foggy')  # 退化图像 (foggy)
            self.dir_B_fog_shake = os.path.join(opt.dataroot, 'Fog_Shake/train/clear') # 摇晃干扰的正常图像 (clear)
            self.dir_A_fog_stain = os.path.join(opt.dataroot, 'Fog_Stain/train/foggy')  # 退化图像 (foggy)
            self.dir_B_fog_stain = os.path.join(opt.dataroot, 'Fog_Stain/train/clear')  # 污渍干扰的正常图像 (clear)

            # Light 大类
            self.dir_A_light_normal = os.path.join(opt.dataroot, 'Light/train/high')  # 退化图像 (low)
            self.dir_B_light_normal = os.path.join(opt.dataroot, 'Light/train/low')  # 无其他干扰的正常图像 (low)
            self.dir_A_light_shake = os.path.join(opt.dataroot, 'Light_Shake/train/high')  # 退化图像 (high)
            self.dir_B_light_shake = os.path.join(opt.dataroot, 'Light_Shake/train/low')  # 摇晃干扰的正常图像 (low)
            self.dir_A_light_stain = os.path.join(opt.dataroot, 'Light_Stain/train/high')  # 退化图像 (high)
            self.dir_B_light_stain = os.path.join(opt.dataroot, 'Light_Stain/train/low')  # 污渍干扰的正常图像 (low)

            # Rain 大类
            self.dir_A_rain_normal = os.path.join(opt.dataroot, 'Rain/train/rainy')  # 退化图像 (rainy)
            self.dir_B_rain_normal = os.path.join(opt.dataroot, 'Rain/train/sunny')  # 无其他干扰的正常图像 (sunny)
            self.dir_A_rain_shake = os.path.join(opt.dataroot, 'Rain_Shake/train/rainy')  # 退化图像 (rainy)
            self.dir_B_rain_shake = os.path.join(opt.dataroot, 'Rain_Shake/train/sunny')  # 摇晃干扰的正常图像 (sunny)
            self.dir_A_rain_stain = os.path.join(opt.dataroot, 'Rain_Stain/train/rainy')  # 退化图像 (rainy)
            self.dir_B_rain_stain = os.path.join(opt.dataroot, 'Rain_Stain/train/sunny')  # 污渍干扰的正常图像 (sunny)
        else :
            # Dust 大类
            # self.dir_A_dust_normal = os.path.join(opt.dataroot, 'Dust/test/dust')  # 退化图像 (dust)
            # self.dir_B_dust_normal = os.path.join(opt.dataroot, 'Dust/test/dust')  # 正常图像 (clean)
            # self.dir_A_dust_shake = os.path.join(opt.dataroot, 'Dust_Shake/test/dust')  # 退化图像 (dust)
            # self.dir_B_dust_shake = os.path.join(opt.dataroot, 'Dust_Shake/test/dust')  # 摇晃干扰的正常图像 (clean)
            # self.dir_A_dust_stain = os.path.join(opt.dataroot, 'Dust_Stain/test/dust')  # 退化图像 (dust)
            # self.dir_B_dust_stain = os.path.join(opt.dataroot, 'Dust_Stain/test/dust')  # 污渍干扰的正常图像 (clean)
            
            self.dir_A_dust_normal = os.path.join(opt.dataroot, 'Dust/train/dust')  # 退化图像 (dust)
            self.dir_B_dust_normal = os.path.join(opt.dataroot, 'Dust/train/clean')  # 正常图像 (clean)
            self.dir_A_dust_shake = os.path.join(opt.dataroot, 'Dust_Shake/train/dust')  # 退化图像 (dust)
            self.dir_B_dust_shake = os.path.join(opt.dataroot, 'Dust_Shake/train/clean')  # 摇晃干扰的正常图像 (clean)
            self.dir_A_dust_stain = os.path.join(opt.dataroot, 'Dust_Stain/train/dust')  # 退化图像 (dust)
            self.dir_B_dust_stain = os.path.join(opt.dataroot, 'Dust_Stain/train/clean')  # 污渍干扰的正常图像 (clean)

            # Fog 大类
            # self.dir_A_fog_normal = os.path.join(opt.dataroot, 'Fog/test/foggy')  # 退化图像 (foggy)
            # self.dir_B_fog_normal = os.path.join(opt.dataroot, 'Fog/test/foggy')  # 正常图像 (clear)
            # self.dir_A_fog_shake = os.path.join(opt.dataroot, 'Fog_Shake/test/foggy')  # 退化图像 (foggy)
            # self.dir_B_fog_shake = os.path.join(opt.dataroot, 'Fog_Shake/test/foggy')  # 摇晃干扰的正常图像 (clear)
            # self.dir_A_fog_stain = os.path.join(opt.dataroot, 'Fog_Stain/test/foggy')  # 退化图像 (foggy)
            # self.dir_B_fog_stain = os.path.join(opt.dataroot, 'Fog_Stain/test/foggy')  # 污渍干扰的正常图像 (clear)
            
            self.dir_A_fog_normal = os.path.join(opt.dataroot, 'Fog/train/foggy')  # 退化图像 (foggy)
            self.dir_B_fog_normal = os.path.join(opt.dataroot, 'Fog/train/clear')  # 正常图像 (clear)
            self.dir_A_fog_shake = os.path.join(opt.dataroot, 'Fog_Shake/train/foggy')  # 退化图像 (foggy)
            self.dir_B_fog_shake = os.path.join(opt.dataroot, 'Fog_Shake/train/clear')  # 摇晃干扰的正常图像 (clear)
            self.dir_A_fog_stain = os.path.join(opt.dataroot, 'Fog_Stain/train/foggy')  # 退化图像 (foggy)
            self.dir_B_fog_stain = os.path.join(opt.dataroot, 'Fog_Stain/train/clear')  # 污渍干扰的正常图像 (clear)

            # Light 大类
            # self.dir_A_light_normal = os.path.join(opt.dataroot, 'Light/test/high')  # 退化图像 (low)
            # self.dir_B_light_normal = os.path.join(opt.dataroot, 'Light/test/high')  # 无其他干扰的正常图像 (low)
            # self.dir_A_light_shake = os.path.join(opt.dataroot, 'Light_Shake/test/high')  # 退化图像 (high)
            # self.dir_B_light_shake = os.path.join(opt.dataroot, 'Light_Shake/test/high')  # 摇晃干扰的正常图像 (low)
            # self.dir_A_light_stain = os.path.join(opt.dataroot, 'Light_Stain/test/high')  # 退化图像 (high)
            # self.dir_B_light_stain = os.path.join(opt.dataroot, 'Light_Stain/test/high')  # 污渍干扰的正常图像 (low)
            
            self.dir_A_light_normal = os.path.join(opt.dataroot, 'Light/train/high')  # 退化图像 (low)
            self.dir_B_light_normal = os.path.join(opt.dataroot, 'Light/train/low')  # 无其他干扰的正常图像 (low)
            self.dir_A_light_shake = os.path.join(opt.dataroot, 'Light_Shake/train/high')  # 退化图像 (high)
            self.dir_B_light_shake = os.path.join(opt.dataroot, 'Light_Shake/train/low')  # 摇晃干扰的正常图像 (low)
            self.dir_A_light_stain = os.path.join(opt.dataroot, 'Light_Stain/train/high')  # 退化图像 (high)
            self.dir_B_light_stain = os.path.join(opt.dataroot, 'Light_Stain/train/low')  # 污渍干扰的正常图像 (low)

            # Rain 大类
            # self.dir_A_rain_normal = os.path.join(opt.dataroot, 'Rain/test/rainy')  # 退化图像 (rainy)
            # self.dir_B_rain_normal = os.path.join(opt.dataroot, 'Rain/test/rainy')  # 无其他干扰的正常图像 (sunny)
            # self.dir_A_rain_shake = os.path.join(opt.dataroot, 'Rain_Shake/test/rainy')  # 退化图像 (rainy)
            # self.dir_B_rain_shake = os.path.join(opt.dataroot, 'Rain_Shake/test/rainy')  # 摇晃干扰的正常图像 (sunny)
            # self.dir_A_rain_stain = os.path.join(opt.dataroot, 'Rain_Stain/test/rainy')  # 退化图像 (rainy)
            # self.dir_B_rain_stain = os.path.join(opt.dataroot, 'Rain_Stain/test/rainy')  # 污渍干扰的正常图像 (sunny)
            
            self.dir_A_rain_normal = os.path.join(opt.dataroot, 'Rain/train/rainy')  # 退化图像 (rainy)
            self.dir_B_rain_normal = os.path.join(opt.dataroot, 'Rain/train/sunny')  # 无其他干扰的正常图像 (sunny)
            self.dir_A_rain_shake = os.path.join(opt.dataroot, 'Rain_Shake/train/rainy')  # 退化图像 (rainy)
            self.dir_B_rain_shake = os.path.join(opt.dataroot, 'Rain_Shake/train/sunny')  # 摇晃干扰的正常图像 (sunny)
            self.dir_A_rain_stain = os.path.join(opt.dataroot, 'Rain_Stain/train/rainy')  # 退化图像 (rainy)
            self.dir_B_rain_stain = os.path.join(opt.dataroot, 'Rain_Stain/train/sunny')  # 污渍干扰的正常图像 (sunny)

        if task == 'dust':
            # 拼接 Dust 大类下的三个小类数据
            self.A_paths = sorted(
                make_dataset_3(self.dir_A_dust_normal, self.dir_A_dust_shake, self.dir_A_dust_stain, opt.max_dataset_size))
            self.B_paths = sorted(
                make_dataset_3(self.dir_B_dust_normal, self.dir_B_dust_shake, self.dir_B_dust_stain, opt.max_dataset_size))

        elif task == 'fog':
            # 拼接 Fog 大类下的三个小类数据
            self.A_paths = sorted(
                make_dataset_3(self.dir_A_fog_normal, self.dir_A_fog_shake, self.dir_A_fog_stain, opt.max_dataset_size))
            self.B_paths = sorted(
                make_dataset_3(self.dir_B_fog_normal, self.dir_B_fog_shake, self.dir_B_fog_stain, opt.max_dataset_size))

        elif task == 'light':
            # 拼接 Light 大类下的三个小类数据
            self.A_paths = sorted(
                make_dataset_3(self.dir_A_light_normal, self.dir_A_light_shake, self.dir_A_light_stain,
                               opt.max_dataset_size))
            self.B_paths = sorted(
                make_dataset_3(self.dir_B_light_normal, self.dir_B_light_shake, self.dir_B_light_stain,
                               opt.max_dataset_size))

        elif task == 'rain':
            # 拼接 Rain 大类下的三个小类数据
            self.A_paths = sorted(make_dataset_3(self.dir_A_rain_normal, self.dir_A_rain_shake, self.dir_A_rain_stain,
                                                 opt.max_dataset_size))
            self.B_paths = sorted(make_dataset_3(self.dir_B_rain_normal, self.dir_B_rain_shake, self.dir_B_rain_stain,
                                                 opt.max_dataset_size))



        self.A_size = len(self.A_paths)
        print(f"A dataset size: {self.A_size}")
        self.B_size = len(self.B_paths)
        print(f"B dataset size: {self.B_size}")
        assert (self.opt.load_size >= self.opt.crop_size)  # crop_size should be smaller than the size of loaded image

    def __getitem__(self, index):
        """Return a data point and its metadata information."""
        # print(f"Accessing index: {index}")

        A_path = self.A_paths[index % self.A_size]
        B_path = self.B_paths[index % self.B_size]

        # print(f"A_path: {A_path}, B_path: {B_path}")

        condition = Image.open(A_path).convert('RGB')  # 退化输入图像
        gt = Image.open(B_path).convert('RGB')  # 正常目标图像

        # 针对强光任务的特殊处理（如果需要保持原逻辑）
        if 'Light' in A_path:
            condition = cv2.cvtColor(np.asarray(condition), cv2.COLOR_RGB2BGR)
            gt = cv2.cvtColor(np.asarray(gt), cv2.COLOR_RGB2BGR)

            if self.crop_patch:
                gt, condition = self.get_patch([gt, condition], self.image_size)

            images = [[gt, condition]]
            p = Augmentor.DataPipeline(images)
            if self.augment_flip:
                p.flip_left_right(1)
            g = p.generator(batch_size=1)
            augmented_images = next(g)

            gt = cv2.cvtColor(augmented_images[0][0], cv2.COLOR_BGR2RGB)
            condition = cv2.cvtColor(augmented_images[0][1], cv2.COLOR_BGR2RGB)

            gt = self.to_tensor(gt)
            condition = self.to_tensor(condition)
        else:
            # 其他任务的通用处理
            w, h = condition.size
            transform_params = get_params(self.opt, condition.size)
            A_transform = get_transform(self.opt, transform_params, grayscale=False)
            B_transform = get_transform(self.opt, transform_params, grayscale=False)
            condition = A_transform(condition)
            gt = B_transform(gt)
            if self.opt.phase == 'train':
                if h < 256 or w < 256:
                    osize = [256, 256]
                    resi = transforms.Resize(osize, transforms.InterpolationMode.BICUBIC)
                    condition = resi(condition)
                    gt = resi(gt)

        return {'adap': condition, 'gt': gt, 'A_paths': A_path, 'B_paths': B_path}

    def __len__(self):
        """Return the total number of images in the dataset."""
        return max(self.A_size, self.B_size)

    def load_flist(self, flist):
        if isinstance(flist, list):
            return flist

        if isinstance(flist, str):
            if os.path.isdir(flist):
                return [p for ext in ['jpg', 'jpeg', 'png', 'bmp'] for p in Path(f'{flist}').glob(f'**/*.{ext}')]

            if os.path.isfile(flist):
                try:
                    return np.genfromtxt(flist, dtype=np.str, encoding='utf-8')
                except:
                    return [flist]
        return []

    def cv2equalizeHist(self, img):
        (b, g, r) = cv2.split(img)
        b = cv2.equalizeHist(b)
        g = cv2.equalizeHist(g)
        r = cv2.equalizeHist(r)
        img = cv2.merge((b, g, r))
        return img

    def to_tensor(self, img):
        img = Image.fromarray(img)
        img_t = TF.to_tensor(img).float()
        return img_t

    def load_name(self, index, sub_dir=False):
        if hasattr(self, 'input') and self.input:
            name = self.input[index]
            if sub_dir == 0:
                return os.path.basename(name)
            elif sub_dir == 1:
                path = os.path.dirname(name)
                sub_dir = (path.split("/"))[-1]
                return f"{sub_dir}_{os.path.basename(name)}"

    def get_patch(self, image_list, patch_size):
        i = 0
        h, w = image_list[0].shape[:2]
        rr = random.randint(0, h - patch_size)
        cc = random.randint(0, w - patch_size)
        for img in image_list:
            image_list[i] = img[rr:rr + patch_size, cc:cc + patch_size, :]
            i += 1
        return image_list

    def pad_img(self, img_list, patch_size, block_size=8):
        i = 0
        for img in img_list:
            img = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
            h, w = img.shape[:2]
            bottom = 0
            right = 0
            if h < patch_size:
                bottom = patch_size - h
                h = patch_size
            if w < patch_size:
                right = patch_size - w
                w = patch_size
            bottom = bottom + (h // block_size) * block_size + (block_size if h % block_size != 0 else 0) - h
            right = right + (w // block_size) * block_size + (block_size if w % block_size != 0 else 0) - w
            img_list[i] = cv2.copyMakeBorder(
                img, 0, bottom, 0, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
            i += 1
        return img_list

    def get_pad_size(self, index, block_size=8):
        img = Image.open(self.input[index])
        patch_size = self.image_size
        img = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        h, w = img.shape[:2]
        bottom = 0
        right = 0
        if h < patch_size:
            bottom = patch_size - h
            h = patch_size
        if w < patch_size:
            right = patch_size - w
            w = patch_size
        bottom = bottom + (h // block_size) * block_size + (block_size if h % block_size != 0 else 0) - h
        right = right + (w // block_size) * block_size + (block_size if w % block_size != 0 else 0) - w
        return [bottom, right]
