import argparse
import os
from config import Config

opt = Config('training.yml')

gpus = ','.join([str(i) for i in opt.GPU])
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = gpus

import torch

torch.backends.cudnn.benchmark = True
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import random
import time
import numpy as np
import utils
from data_RGB import get_training_data, get_validation_data
from SG import SGNet
import losses
from warmup_scheduler.scheduler import GradualWarmupScheduler
from tqdm import tqdm


def _tensor_size(t):
    return t.size()[1] * t.size()[2] * t.size()[3]


parser = argparse.ArgumentParser(description="org")

parser.add_argument("--batch_size", type=int, default=1, help="Training batch size")
parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
parser.add_argument("--result_dir", type=str, default="logs", help='path of log files')
parser.add_argument("--train_dir", type=str, default=r"D:\desktop\dataset\images_224", help='path of log files')
parser.add_argument("--noise_dir", type=str, default=r"D:\desktop\dataset\adv_vgg16\BIM_test", help='path of log files')
parser.add_argument("--heat_dir", type=str, default=r"D:\desktop\dataset\heatmap_1000\VGG16_lrp_gray", help='path of log files')
opt = parser.parse_args()


if __name__ == '__main__':

    ######### Set Seeds ###########
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)

    start_epoch = 1


    model_dir = opt.result_dir
    utils.mkdir(model_dir)

    train_dir = opt.train_dir
    noise_dir = opt.noise_dir
    heat_dir = opt.heat_dir
    ######### Model ###########
    # 1 for grayscale image, 3 for color image
    model_restoration = SGNet()
    model_restoration.cuda()

    device_ids = [i for i in range(torch.cuda.device_count())]
    if torch.cuda.device_count() > 1:
        print("\n\nLet's use", torch.cuda.device_count(), "GPUs!\n\n")

    new_lr = opt.lr

    optimizer = optim.Adam(model_restoration.parameters(), lr=new_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-8)
    if len(device_ids) > 1:
        model_restoration = nn.DataParallel(model_restoration, device_ids=device_ids)

    ######### Loss ###########
    criterion1 = losses.CharbonnierLoss()
    criterion2 = losses.EdgeLoss()

    ######### DataLoaders ###########
    train_dataset = get_training_data(train_dir, noise_dir, heat_dir)
    train_loader = DataLoader(dataset=train_dataset, batch_size=opt.batch_size, shuffle=True, num_workers=0,
                              drop_last=False, pin_memory=True)

    print('===> Start Epoch {} End Epoch {}'.format(start_epoch, opt.epochs + 1))
    print('===> Loading datasets')
    best_psnr = 0
    best_epoch = 0
    best_iter = 0

    eval_now = len(train_loader) // 3 - 1
    print(f"\nEval after every {eval_now} Iterations !!!\n")

    for epoch in range(start_epoch, opt.epochs + 1):
        epoch_start_time = time.time()
        epoch_loss = 0
        train_id = 1

        model_restoration.train()
        for i, data in enumerate(tqdm(train_loader), 0):

            # zero_grad
            for param in model_restoration.parameters():
                param.grad = None

            target = data[0].cuda()
            input_ = data[1].cuda()
            heat_ = data[2].cuda()
            restored, noise_level = model_restoration(input_, heat_)

            h_x = noise_level.size()[2]
            w_x = noise_level.size()[3]
            count_h = _tensor_size(noise_level[:, :, 1:, :])
            count_w = _tensor_size(noise_level[:, :, :, 1:])

            h_tv = torch.pow((noise_level[:, :, 1:, :] - noise_level[:, :, :h_x - 1, :]), 2).sum()
            w_tv = torch.pow((noise_level[:, :, :, 1:] - noise_level[:, :, :, :w_x - 1]), 2).sum()
            tvloss = h_tv / count_h + w_tv / count_w

            # Compute loss at each stage
            loss = criterion1(torch.clamp(restored, 0, 1), target) + 0.1 * criterion2(torch.clamp(restored, 0, 1),
                                                                                      target) + 0.05 * tvloss

            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

            #### Evaluation ####
            # if i % eval_now == 0 and i > 0 and (epoch in [1, 25, 45] or epoch > 60):

        torch.save({'epoch': epoch,
                    'state_dict': model_restoration.state_dict(),
                    'optimizer': optimizer.state_dict()
                    }, os.path.join(model_dir, f"model_epoch_{epoch}.pth"))

        print("------------------------------------------------------------------")
        print("Epoch: {}\tTime: {:.4f}\tLoss: {:.4f}\t".format(epoch, time.time() - epoch_start_time, epoch_loss))
        print("------------------------------------------------------------------")
