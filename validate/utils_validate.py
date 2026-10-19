import torch
import torchvision
import torchvision.transforms as transforms


class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.avg = 0
        self.sum = 0
        self.cnt = 0
        self.val = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.cnt += n
        self.avg = self.sum / self.cnt


def accuracy(output, target, topk=(1,)):
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.reshape(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def get_parameters(model):
    group_no_weight_decay = []
    group_weight_decay = []
    for pname, p in model.named_parameters():
        if pname.find('weight') >= 0 and len(p.size()) > 1:
            # print('include ', pname, p.size())
            group_weight_decay.append(p)
        else:
            # print('not include ', pname, p.size())
            group_no_weight_decay.append(p)
    assert len(list(model.parameters())) == len(
        group_weight_decay) + len(group_no_weight_decay)
    groups = [dict(params=group_weight_decay), dict(
        params=group_no_weight_decay, weight_decay=0.)]
    return groups

def load_val_loader(args):
    if args.dataset_name == "cifar100":
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=args.mean_norm, std=args.std_norm)
        ])
    elif args.dataset_name == "imagenet1k" or args.dataset_name == "imagewoof" or args.dataset_name=='imagenet-nette':
        transform_test = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=args.mean_norm, std=args.std_norm)
        ])
    elif args.dataset_name == "tiny_imagenet":
         transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=args.mean_norm, std=args.std_norm)
        ])
    else:
        raise NotImplementedError(f"dataset {args.dataset_name} not implemented")
    
    test_set = torchvision.datasets.ImageFolder(root=args.val_dir, transform=transform_test)

    testloader = torch.utils.data.DataLoader(
        test_set, batch_size=256, shuffle=False, num_workers=10, pin_memory=True,
        persistent_workers=True)
    return testloader
