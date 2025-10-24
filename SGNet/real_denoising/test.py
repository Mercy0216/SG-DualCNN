import numpy as np
import os
import argparse

from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image

import torch
import torch.nn as nn
import utils
from SG import SGNet
from skimage import img_as_ubyte
import scipy.io as sio

from real_denoising.data_RGB import get_training_data

parser = argparse.ArgumentParser(description='Image Denoising using MPRNet')
parser.add_argument('--train_dir', default=r'D:\desktop\dataset\noise_25', type=str,
                    help='Directory of validation images')
parser.add_argument('--noise_dir', default=r'D:\desktop\dataset\adv_vgg16\DANAA_test', type=str,
                    help='Directory of validation images')
parser.add_argument('--heat_dir', default=r'D:\desktop\dataset\heatmap_1000\VGG16_lrp_gray', type=str,
                    help='Directory of validation images')
parser.add_argument('--result_dir', default='./DANAA_test', type=str, help='Directory for results')
parser.add_argument('--weights', default='./models/model_epoch_20.pth', type=str, help='Path to weights')
parser.add_argument('--gpus', default='0', type=str, help='CUDA_VISIBLE_DEVICES')
parser.add_argument('--save_images', default=True, help='Save denoised images in result directory')

args = parser.parse_args()

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus


utils.mkdir(args.result_dir)

# 1 for grayscale image, 3 for color image
model_restoration = SGNet()

utils.load_checkpoint(model_restoration, args.weights)
print("===>Testing using weights: ", args.weights)
model_restoration.cuda()
model_restoration = nn.DataParallel(model_restoration)
model_restoration.eval()

# Process data
train_dataset = get_training_data(args.train_dir, args.noise_dir, args.heat_dir)
train_loader = DataLoader(dataset=train_dataset, batch_size=1, shuffle=False, num_workers=0,
                          drop_last=False, pin_memory=True)

with torch.no_grad():
    for idx, data in enumerate(tqdm(train_loader)):
        # Load image
        target = data[0].cuda()
        input_ = data[1].cuda()
        heat_ = data[2].cuda()
        # Denoise image
        restored_patch, noise_level  = model_restoration(input_, heat_)
        # restored_patch = torch.clamp(restored_patch, 0, 1).cpu().detach().permute(0, 2, 3, 1).squeeze(0)
        restored_img = torch.clamp(restored_patch, 0, 1).cpu().detach().permute(0, 2, 3, 1).squeeze(0)

        # Save denoised image
        if args.save_images:
            save_file = os.path.join(args.result_dir, f'{idx:04d}.png')
            utils.save_img(save_file, img_as_ubyte(restored_img))



