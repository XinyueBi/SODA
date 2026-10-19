"""SODA relabel stage: pre-compute FKD soft labels of the synthetic images.

For every epoch the crop coordinates, flip flags, CutMix parameters and the averaged
teacher logits of each batch are saved under <fkd-path>_bs<batch>_ipc<ipc>/epoch_<e>/,
and the validate stage replays exactly the same batches.
"""
import argparse
import os
import platform
import sys

import torch
import torch.backends.cudnn as cudnn
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from utils_fkd import (ComposeWithCoords, ImageFolder_FKD_MIX, RandomHorizontalFlipWithRes,
                       RandomResizedCropWithCoords, count_image_files, dataset_info, load_model,
                       mix_aug)

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(current_dir))
import recover.utils_recover as ure

parser = argparse.ArgumentParser(description='FKD soft label generation with mix augmentation')
parser.add_argument('--syn-data-path', required=True, type=str,
                    help='synthetic images (ImageFolder layout)')
parser.add_argument('--fkd-path', required=True, type=str,
                    help='output prefix; labels go to <fkd-path>_bs<batch-size>_ipc<ipc>')
parser.add_argument('--dataset-name', default='cifar100', type=str,
                    choices=['cifar100', 'tiny_imagenet', 'imagenet-nette', 'imagewoof', 'imagenet1k'])
parser.add_argument('--model-choice', nargs='+', required=True,
                    help='teacher checkpoints (or torchvision names with --online); logits are averaged')
parser.add_argument('--online', action='store_true',
                    help='use torchvision ImageNet-1K weights (imagenet1k only)')
parser.add_argument('--eval-mode', type=str, default="F", choices=['T', 'F'],
                    help='T: teachers in eval mode; F: teachers stay in train mode, i.e. batch statistics '
                         'of the synthetic batch are used (BSSL)')
parser.add_argument('-j', '--workers', default=4, type=int)
parser.add_argument('-b', '--batch-size', default=16, type=int,
                    help='must equal the validate batch size')
parser.add_argument('--epochs', default=300, type=int)
parser.add_argument("--min-scale-crops", type=float, default=0.08, help="RandomResizedCrop min scale")
parser.add_argument("--max-scale-crops", type=float, default=1., help="RandomResizedCrop max scale")
parser.add_argument('--use-fp16', dest='use_fp16', action='store_true', help='store soft labels in fp16')
parser.add_argument('--fkd-seed', default=42, type=int, help='seed of the batch sampler (must match validate)')
parser.add_argument('--mix-type', default=None, type=str, choices=['mixup', 'cutmix', None])
parser.add_argument('--mixup', type=float, default=0.8, help='mixup alpha')
parser.add_argument('--cutmix', type=float, default=1.0, help='cutmix alpha')


def set_worker_sharing_strategy(worker_id: int) -> None:
    torch.multiprocessing.set_sharing_strategy('file_descriptor' if platform.system() == 'Linux' else 'file_system')


def main():
    args = parser.parse_args()
    args.mode = 'fkd_save'
    args.mean_norm, args.std_norm, args.ncls, args.input_size = dataset_info(args.dataset_name)

    ipc = int(count_image_files(args.syn_data_path) / args.ncls)
    args.fkd_path = args.fkd_path + f'_bs{args.batch_size}_ipc{ipc}'
    os.makedirs(args.fkd_path, exist_ok=True)

    teacher_model_lis = []
    for model_name in args.model_choice:
        model = ure.load_online_model(model_name, args) if args.online else load_model(args, model_name)
        model = model.cuda()
        for param in model.parameters():
            param.requires_grad = False
        if args.eval_mode == 'T':
            model.eval()
        teacher_model_lis.append(model)
    print(f"Total model amount: {len(teacher_model_lis)}")
    print('Not Applying BSSL' if args.eval_mode == 'T' else 'Applying BSSL')
    cudnn.benchmark = True

    print("process data from {}".format(args.syn_data_path))
    normalize = transforms.Normalize(mean=args.mean_norm, std=args.std_norm)
    train_dataset = ImageFolder_FKD_MIX(
        fkd_path=args.fkd_path,
        mode=args.mode,
        root=args.syn_data_path,
        transform=ComposeWithCoords(transforms=[
            RandomResizedCropWithCoords(size=args.input_size,
                                        scale=(args.min_scale_crops, args.max_scale_crops),
                                        interpolation=InterpolationMode.BILINEAR),
            RandomHorizontalFlipWithRes(),
            transforms.ToTensor(),
            normalize,
        ]))

    generator = torch.Generator()
    generator.manual_seed(args.fkd_seed)
    sampler = torch.utils.data.RandomSampler(train_dataset, generator=generator)
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.workers, pin_memory=True,
        worker_init_fn=set_worker_sharing_strategy)

    for epoch in tqdm(range(args.epochs)):
        dir_path = os.path.join(args.fkd_path, 'epoch_{}'.format(epoch))
        os.makedirs(dir_path, exist_ok=True)
        save(train_loader, teacher_model_lis, dir_path, args)


@torch.no_grad()
def save(train_loader, model_lis, dir_path, args):
    """Generate the averaged soft labels of one epoch and save them per batch."""
    weight = 1.0 / len(model_lis)
    for batch_idx, (images, target, flip_status, coords_status) in enumerate(train_loader):
        images = images.cuda()
        images, mix_index, mix_lam, mix_bbox = mix_aug(images, args)

        output = torch.stack([_model(images) * weight for _model in model_lis], 0).sum(0)
        if args.use_fp16:
            output = output.half()

        batch_config = [coords_status, flip_status, mix_index, mix_lam, mix_bbox, output.cpu()]
        torch.save(batch_config, os.path.join(dir_path, 'batch_{}.tar'.format(batch_idx)))


if __name__ == '__main__':
    main()
