import os
from torch.utils.data import Dataset
import torch
from PIL import Image
import torchvision.transforms.functional as TF
import random


def is_image_file(filename):
    return any(filename.endswith(extension) for extension in ['jpeg', 'JPEG', 'jpg', 'png', 'JPG', 'PNG', 'gif', 'bmp'])


class DataLoaderTrain(Dataset):
    def __init__(self, rgb_dir, noise_dir, heat_dir):
        super(DataLoaderTrain, self).__init__()

        inp_files = sorted(os.listdir(noise_dir))
        tar_files = sorted(os.listdir(rgb_dir))
        heat_files = sorted(os.listdir(heat_dir))
        self.inp_filenames = [os.path.join(noise_dir, x) for x in inp_files]
        self.tar_filenames = [os.path.join(rgb_dir, x) for x in tar_files]
        self.heat_filenames = [os.path.join(heat_dir, x) for x in heat_files]

        self.sizex = len(self.tar_filenames)  # get the size of target



    def __len__(self):
        return self.sizex

    def __getitem__(self, index):
        index_ = index % self.sizex


        inp_path = self.inp_filenames[index_]
        tar_path = self.tar_filenames[index_]
        heat_path = self.heat_filenames[index_]
        inp_img = Image.open(inp_path)
        tar_img = Image.open(tar_path)
        heat_img = Image.open(heat_path)
        inp_img = TF.to_tensor(inp_img)
        tar_img = TF.to_tensor(tar_img)
        heat_img = TF.to_tensor(heat_img)
        filename = os.path.splitext(os.path.split(tar_path)[-1])[0]

        return tar_img, inp_img, heat_img, filename


class DataLoaderVal(Dataset):
    def __init__(self, rgb_dir, img_options=None, rgb_dir2=None):
        super(DataLoaderVal, self).__init__()

        inp_files = sorted(os.listdir(os.path.join(rgb_dir, 'input')))
        tar_files = sorted(os.listdir(os.path.join(rgb_dir, 'target')))

        self.inp_filenames = [os.path.join(rgb_dir, 'input', x) for x in inp_files if is_image_file(x)]
        self.tar_filenames = [os.path.join(rgb_dir, 'target', x) for x in tar_files if is_image_file(x)]

        self.img_options = img_options
        self.sizex = len(self.tar_filenames)  # get the size of target

        self.ps = self.img_options['patch_size']

    def __len__(self):
        return self.sizex

    def __getitem__(self, index):
        index_ = index % self.sizex
        ps = self.ps

        inp_path = self.inp_filenames[index_]
        tar_path = self.tar_filenames[index_]

        inp_img = Image.open(inp_path)
        tar_img = Image.open(tar_path)

        # Validate on center crop
        if self.ps is not None:
            inp_img = TF.center_crop(inp_img, (ps, ps))
            tar_img = TF.center_crop(tar_img, (ps, ps))

        inp_img = TF.to_tensor(inp_img)
        tar_img = TF.to_tensor(tar_img)

        filename = os.path.splitext(os.path.split(tar_path)[-1])[0]

        return tar_img, inp_img, filename


class DataLoaderTest(Dataset):
    def __init__(self, inp_dir, img_options):
        super(DataLoaderTest, self).__init__()

        inp_files = sorted(os.listdir(inp_dir))
        self.inp_filenames = [os.path.join(inp_dir, x) for x in inp_files if is_image_file(x)]

        self.inp_size = len(self.inp_filenames)
        self.img_options = img_options

    def __len__(self):
        return self.inp_size

    def __getitem__(self, index):
        path_inp = self.inp_filenames[index]
        filename = os.path.splitext(os.path.split(path_inp)[-1])[0]
        inp = Image.open(path_inp)

        inp = TF.to_tensor(inp)
        return inp, filename
