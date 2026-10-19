import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
from models import *


def format_int_to_str(number):
    return "{:05}".format(number)


def lr_policy(lr_fn):
    def _alr(optimizer, iteration, epoch):
        lr = lr_fn(iteration, epoch)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

    return _alr


def lr_cosine_policy(base_lr, warmup_length, epochs):
    def _lr_fn(iteration, epoch):
        if epoch < warmup_length:
            lr = base_lr * (epoch + 1) / warmup_length
        else:
            e = epoch - warmup_length
            es = epochs - warmup_length
            lr = 0.5 * (1 + np.cos(np.pi * e / es)) * base_lr
        return lr

    return lr_policy(_lr_fn)


def clip(image_tensor, args):
    """Clamp a normalised image to the valid [0, 1] pixel range."""
    mean = np.array(args.mean_norm)
    std = np.array(args.std_norm)
    for c in range(3):
        m, s = mean[c], std[c]
        image_tensor[:, c] = torch.clamp(image_tensor[:, c], -m / s, (1 - m) / s)
    return image_tensor


def denormalize(image_tensor, args):
    mean = np.array(args.mean_norm)
    std = np.array(args.std_norm)
    for c in range(3):
        m, s = mean[c], std[c]
        image_tensor[:, c] = torch.clamp(image_tensor[:, c] * s + m, 0, 1)
    return image_tensor


class BNFeatureHook():
    """Forward hook on a BatchNorm2d layer: batch statistics and their distance
    (r_feature) to the layer's running statistics."""

    def __init__(self, module):
        self.module = module
        self.r_feature = None
        self.batch_mean = None
        self.batch_var = None
        self.running_mean = None
        self.running_var = None
        self.hook = None
        self._hook_registered = False
        self.enable()

    def hook_fn(self, module, input, output):
        x = input[0]
        var, mean = torch.var_mean(x, [0, 2, 3], unbiased=False)
        t_mean = module.running_mean.data
        t_var = module.running_var.data
        self.batch_mean = mean
        self.batch_var = var
        self.running_mean = t_mean
        self.running_var = t_var
        self.r_feature = torch.norm(t_var - var, 2) + torch.norm(t_mean - mean, 2)

    def enable(self):
        if self._hook_registered:
            return
        self.hook = self.module.register_forward_hook(self.hook_fn)
        self._hook_registered = True

    def disable(self):
        if not self._hook_registered:
            return
        self.hook.remove()
        self.hook = None
        self._hook_registered = False
        self.r_feature = None
        self.batch_mean = None
        self.batch_var = None
        self.running_mean = None
        self.running_var = None

    def close(self):
        self.disable()


def load_model(model, num_classes):
    """Small-resolution (CIFAR / Tiny-ImageNet) architectures from `models/`."""
    if model == 'ResNet18':
        net = ResNet18(num_classes)
    elif model == 'ResNet50':
        net = ResNet50(num_classes)
    elif model == 'ResNet101':
        net = ResNet101(num_classes)
    elif model in ('Densenet121', 'DenseNet121'):
        net = DenseNet121(num_classes)
    elif model == 'MobileNetV2':
        net = MobileNetV2(num_classes)
    elif model == 'ShuffleNetV2':
        net = ShuffleNetV2(net_size=1, ncls=num_classes)
    elif model == 'ShuffleNetV2_0_5':
        net = ShuffleNetV2(net_size=0.5, ncls=num_classes)
    else:
        raise ValueError(f'Model {model} not supported')
    return net


def normalize(image, args):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32) / 255.0
    return (image - args.mean_norm) / args.std_norm


def initialize_patch_data(start_label_idx, end_label_idx, args, ipc_id):
    """Load the initial patch of every class in [start, end) for image id `ipc_id`.

    Patches live in <patch_dir>/<patch_diff>/<class:05d>/class<class:05d>_id<ipc_id:05d>.jpg
    """
    patch_dir = os.path.join(args.patch_dir, args.patch_diff)
    all_images = []
    for i in range(start_label_idx, end_label_idx):
        current_class_name = format_int_to_str(i)
        curr_file_name = os.path.join(patch_dir, current_class_name,
                                      f'class{current_class_name}_id{ipc_id:05d}.jpg')
        all_images.append(normalize(cv2.imread(curr_file_name), args))

    initialised_data = np.transpose(np.array(all_images), (0, 3, 1, 2))  # (N, C, H, W)
    N, C, _, _ = initialised_data.shape
    init_input_size = args.input_size_lis[0]
    if init_input_size != args.input_size:
        downsampled_data = np.zeros((N, C, init_input_size, init_input_size), dtype=np.float32)
        for i in range(N):
            for j in range(C):
                downsampled_data[i, j] = cv2.resize(initialised_data[i, j], (init_input_size, init_input_size),
                                                    interpolation=cv2.INTER_LINEAR)
    else:
        downsampled_data = initialised_data
    patch_data = torch.tensor(downsampled_data, dtype=torch.float, device="cuda", requires_grad=True)
    init_data = torch.tensor(initialised_data, dtype=torch.float, device="cuda")
    return patch_data, init_data


def _load_state_dict(model, path):
    state_dict = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(state_dict, dict) and 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']
    model.load_state_dict(state_dict)
    return model


def load_recover_model(recover_model_name_list, args, device):
    """Load the frozen teachers and attach a BN hook to every BatchNorm2d layer."""
    all_recover_model_list = []
    BN_hooks = []
    for curr_recover_model_name in recover_model_name_list:
        if args.pretrained_model_type == 'offline':
            arch = os.path.splitext(os.path.basename(curr_recover_model_name))[0].split('_')[0]
            if args.dataset_name in ('imagewoof', 'imagenet-nette', 'imagenet1k'):
                # torchvision architectures (classifier resized for the 10-class subsets)
                if arch == 'ResNet18':
                    curr_recover_model = models.resnet18(weights=None)
                elif arch == 'ResNet50':
                    curr_recover_model = models.resnet50(weights=None)
                elif arch in ('Densenet121', 'DenseNet121'):
                    curr_recover_model = models.densenet121(weights=None)
                elif arch == 'MobileNetV2':
                    curr_recover_model = models.mobilenet_v2(weights=None)
                elif arch == 'ShuffleNetV2':
                    curr_recover_model = models.shufflenet_v2_x1_0(weights=None)
                else:
                    raise ValueError(f'Model {arch} not supported')
                if args.ncls != 1000:
                    if arch in ('Densenet121', 'DenseNet121'):
                        curr_recover_model.classifier = nn.Linear(curr_recover_model.classifier.in_features, args.ncls)
                    elif arch == 'MobileNetV2':
                        curr_recover_model.classifier[-1] = nn.Linear(curr_recover_model.classifier[-1].in_features, args.ncls)
                    else:
                        curr_recover_model.fc = nn.Linear(curr_recover_model.fc.in_features, args.ncls)
            else:
                # CIFAR-100 / Tiny-ImageNet: file name is <Arch>_ep<epoch>.pth or <Arch>.pth
                arch = os.path.splitext(os.path.basename(curr_recover_model_name))[0].split('_ep')[0]
                curr_recover_model = load_model(arch, args.ncls)
            _load_state_dict(curr_recover_model, curr_recover_model_name)
        else:
            curr_recover_model = load_online_model(curr_recover_model_name, args)
        curr_recover_model = curr_recover_model.to(device)

        curr_recover_model.eval()
        for p in curr_recover_model.parameters():
            p.requires_grad = False
        all_recover_model_list.append(curr_recover_model)

        BN_hooks.append([BNFeatureHook(module) for module in curr_recover_model.modules()
                         if isinstance(module, nn.BatchNorm2d)])

    return all_recover_model_list, BN_hooks


def load_online_model(model_name, args):
    """torchvision ImageNet-1K weights."""
    if args.dataset_name != 'imagenet1k':
        raise NotImplementedError(f"online teachers are only available for imagenet1k, not {args.dataset_name}")
    if model_name == 'MobileNetV2':
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    elif model_name == 'ResNet18':
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    elif model_name == 'ResNet50':
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    elif model_name in ('Densenet121', 'DenseNet121'):
        model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    elif model_name == 'ShuffleNetV2':
        model = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1)
    else:
        raise ValueError(f"Model {model_name} is not supported")
    return model
