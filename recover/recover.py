"""SODA recover stage: synthesize images from pre-trained teachers.

Each image is initialised from a real patch, then optimised with cross-entropy plus a
BatchNorm-statistics loss over a pool of teachers (one teacher per iteration, round robin).
SODA adds two things on top of plain BN matching:
  * BN-skip window -- for iterations in [bn_skip_ratio_start, bn_skip_ratio_end) of the total
    budget the BN loss is dropped and only the fixed (ResNet-18) teacher is used (CE only).
  * Adaptive BN-layer selection -- outside the window, every BN layer is scored by its
    normalised statistic mismatch and only the smallest set of layers covering
    `--bn-selection-coverage` of the total score is matched (scores refreshed every
    `--bn-score-interval` active iterations).
Between optimisation stages the image is resized and mixed back with the initial patch
(data residual: x <- alpha * x + (1 - alpha) * patch).
"""
import argparse
import collections
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torchvision import transforms

import utils_recover as utils_re


class AdaptiveBNSelector:
    _selection_registry = {}

    def __init__(
        self,
        score_type="mismatch_only",
        selection_mode="coverage",
        score_eps=1e-5,
        selection_coverage=0.5,
        selection_topk=None,
        selection_threshold=None,
        selection_min_layers=1,
        selection_max_layers=None,
    ):
        self.score_type = score_type
        self.selection_mode = selection_mode
        self.score_eps = score_eps
        self.selection_coverage = selection_coverage
        self.selection_topk = selection_topk
        self.selection_threshold = selection_threshold
        self.selection_min_layers = max(1, int(selection_min_layers))
        self.selection_max_layers = selection_max_layers
        self._hook_group_cache = {}
        self._target_tensor_cache = {}

    @classmethod
    def register_selection_mode(cls, name):
        def decorator(fn):
            cls._selection_registry[name] = fn
            return fn
        return decorator

    @staticmethod
    def _score_device(hooks):
        if not hooks:
            return torch.device("cpu")
        return hooks[0].module.running_mean.device

    def _resolve_max_layers(self, n_total):
        if self.selection_max_layers is None:
            return n_total
        return max(self.selection_min_layers, min(int(self.selection_max_layers), n_total))

    def _group_hooks_by_num_features(self, hooks):
        cache_key = tuple(id(hook) for hook in hooks)
        cached = self._hook_group_cache.get(cache_key)
        if cached is not None:
            return cached

        grouped = collections.defaultdict(list)
        for idx, hook in enumerate(hooks):
            if hook.batch_mean is None:
                grouped[None].append(idx)
            else:
                grouped[int(hook.batch_mean.numel())].append(idx)

        groups = list(grouped.items())
        self._hook_group_cache[cache_key] = groups
        return groups

    @staticmethod
    def _tensor_signature(tensor):
        return (
            tensor.data_ptr(),
            tuple(tensor.shape),
            str(tensor.device),
            str(tensor.dtype),
            getattr(tensor, "_version", None),
        )

    def _get_group_targets(self, hooks, indices, eps):
        cache_key = (tuple(id(hook) for hook in hooks), tuple(indices), float(eps))
        signature = tuple(
            (
                self._tensor_signature(hooks[idx].running_mean),
                self._tensor_signature(hooks[idx].running_var),
            )
            for idx in indices
        )

        cached = self._target_tensor_cache.get(cache_key)
        if cached is not None and cached["signature"] == signature:
            return cached["t_mean"], cached["t_var"], cached["denom"]

        t_mean = torch.stack([hooks[idx].running_mean for idx in indices], dim=0)
        t_var = torch.stack([hooks[idx].running_var for idx in indices], dim=0)
        denom = torch.sqrt(t_var + eps)
        self._target_tensor_cache[cache_key] = {
            "signature": signature,
            "t_mean": t_mean,
            "t_var": t_var,
            "denom": denom,
        }
        return t_mean, t_var, denom

    def compute_scores(self, hooks):
        """Per-layer score from the normalised mean/variance mismatch of the current batch.

        Layers with the same channel count are scored together in one batched op.
        """
        if not hooks:
            return torch.zeros(0, dtype=torch.float32)
        score_type = self.score_type
        eps = self.score_eps
        scores = torch.zeros(len(hooks), device=self._score_device(hooks), dtype=torch.float32)

        with torch.no_grad():
            for num_features, indices in self._group_hooks_by_num_features(hooks):
                if num_features is None:
                    continue

                mean_d = torch.stack([hooks[idx].batch_mean.detach() for idx in indices], dim=0)
                var_d = torch.stack([hooks[idx].batch_var.detach() for idx in indices], dim=0)
                t_mean, t_var, denom = self._get_group_targets(hooks, indices, eps)
                mean_mismatch = ((mean_d - t_mean) / denom).abs().mean(dim=1)
                var_mismatch = ((var_d - t_var) / denom).abs().mean(dim=1)
                mismatch = mean_mismatch + var_mismatch

                if score_type == "mean_only":
                    grouped_scores = mean_mismatch.float()
                elif score_type == "variance_only":
                    grouped_scores = var_mismatch.float()
                elif score_type == "mismatch_only":
                    grouped_scores = mismatch.float()
                else:
                    feat_e = (var_d + mean_d.pow(2)).mean(dim=1)
                    if score_type == "mismatch_x_energy":
                        grouped_scores = (mismatch * feat_e).float()
                    else:  # mismatch_x_activation_var
                        grouped_scores = (mismatch * (feat_e - mean_d.mean(dim=1).pow(2))).float()

                scores[indices] = grouped_scores

        return scores

    def select_layers(self, scores):
        if self.selection_mode not in self._selection_registry:
            raise ValueError(f"Unsupported --bn-selection-mode: {self.selection_mode}")
        return list(self._selection_registry[self.selection_mode](self, scores))

    def summarize_selection(self, scores, selected_idx):
        clamped_scores = scores.clamp_min(0)
        total_score = float(clamped_scores.sum().item()) if scores.numel() > 0 else 0.0
        selected_score = float(clamped_scores[selected_idx].sum().item()) if selected_idx else 0.0
        values = scores.detach().cpu()
        return {
            "total_layers": int(scores.numel()),
            "selected_layers": len(selected_idx),
            "achieved_coverage": (selected_score / total_score) if total_score > 0.0 else 0.0,
            "score_min": float(values.min().item()) if values.numel() > 0 else 0.0,
            "score_max": float(values.max().item()) if values.numel() > 0 else 0.0,
            "score_mean": float(values.mean().item()) if values.numel() > 0 else 0.0,
        }


@AdaptiveBNSelector.register_selection_mode("all")
def _select_all_layers(selector, scores):
    if scores.numel() == 0:
        return []
    return torch.argsort(scores, descending=True).tolist()


@AdaptiveBNSelector.register_selection_mode("topk")
def _select_topk_layers(selector, scores):
    n_total = int(scores.numel())
    max_layers = selector._resolve_max_layers(n_total)
    requested = selector.selection_topk if selector.selection_topk is not None else n_total
    n_select = max(selector.selection_min_layers, min(int(requested), max_layers, n_total))
    return torch.argsort(scores, descending=True)[:n_select].tolist()


@AdaptiveBNSelector.register_selection_mode("threshold")
def _select_threshold_layers(selector, scores):
    ranked_idx = torch.argsort(scores, descending=True)
    ranked_scores = scores[ranked_idx]
    threshold = float("-inf") if selector.selection_threshold is None else float(selector.selection_threshold)
    selected = ranked_idx[ranked_scores >= threshold].tolist()
    max_layers = selector._resolve_max_layers(int(scores.numel()))
    if len(selected) < selector.selection_min_layers:
        selected = ranked_idx[:selector.selection_min_layers].tolist()
    return selected[:max_layers]


@AdaptiveBNSelector.register_selection_mode("coverage")
def _select_coverage_layers(selector, scores):
    """Smallest set of top-scored layers whose (non-negative) scores reach the coverage target."""
    ranked_idx = torch.argsort(scores, descending=True)
    ranked_scores = scores[ranked_idx]
    n_total = int(scores.numel())
    max_layers = selector._resolve_max_layers(n_total)
    nonnegative_scores = ranked_scores.clamp_min(0)
    total_score = float(nonnegative_scores.sum().item()) if ranked_scores.numel() > 0 else 0.0

    n_select = selector.selection_min_layers
    if total_score > 0.0:
        coverage_curve = nonnegative_scores.cumsum(0) / total_score
        reached_target = torch.nonzero(coverage_curve >= selector.selection_coverage, as_tuple=False)
        if reached_target.numel() > 0:
            n_select = int(reached_target[0].item()) + 1
        else:
            n_select = n_total

    n_select = max(selector.selection_min_layers, min(n_select, max_layers, n_total))
    return ranked_idx[:n_select].tolist()


@AdaptiveBNSelector.register_selection_mode("adaptive_coverage")
def _select_adaptive_coverage_layers(selector, scores):
    """Coverage target set from the effective number of layers (ESS / n_total)."""
    ranked_idx = torch.argsort(scores, descending=True)
    ranked_scores = scores[ranked_idx]
    n_total = int(scores.numel())
    max_layers = selector._resolve_max_layers(n_total)
    nonnegative_scores = ranked_scores.clamp_min(0)
    total_score = float(nonnegative_scores.sum().item()) if ranked_scores.numel() > 0 else 0.0

    n_select = selector.selection_min_layers
    if total_score > 0.0:
        probs = nonnegative_scores / total_score
        adaptive_coverage = (1.0 / float((probs ** 2).sum().item())) / n_total
        coverage_curve = nonnegative_scores.cumsum(0) / total_score
        reached_target = torch.nonzero(coverage_curve >= adaptive_coverage, as_tuple=False)
        if reached_target.numel() > 0:
            n_select = int(reached_target[0].item()) + 1
        else:
            n_select = n_total

    n_select = max(selector.selection_min_layers, min(n_select, max_layers, n_total))
    return ranked_idx[:n_select].tolist()


def _resolve_per_model_values(values, n_models, arg_name):
    if isinstance(values, (list, tuple)):
        if len(values) == 1:
            return [values[0] for _ in range(n_models)]
        if len(values) != n_models:
            raise ValueError(f"{arg_name} must provide either 1 value or exactly {n_models} values "
                             f"(got {len(values)})")
        return list(values)
    return [values for _ in range(n_models)]


def find_fixed_resnet18_teacher_idx(model_name_list):
    for idx, model_name in enumerate(model_name_list):
        if "resnet18" in str(model_name).lower():
            return idx
    return 0


def get_images(args, device, ipc_id, is_first_ipc):
    batch_size = args.batch_size
    targets_all = torch.LongTensor(np.arange(args.ncls))

    recover_model_name_list = args.teacher_model_list
    recover_model_list, BN_hooks = utils_re.load_recover_model(recover_model_name_list, args, device)
    if args.bn_skip_fix_model_idx is not None:
        fixed_teacher_idx = args.bn_skip_fix_model_idx
    else:
        fixed_teacher_idx = find_fixed_resnet18_teacher_idx(recover_model_name_list)
    if args.bn_skip_teacher_mode == "fixed":
        print(f"[Teacher Routing] mode=fixed | BN-skip teacher = {recover_model_name_list[fixed_teacher_idx]}")
    else:
        print(f"[Teacher Routing] mode=un-fixed | BN-skip iterations rotate through all "
              f"{len(recover_model_name_list)} teachers")

    # the first BN layer is up-weighted, as in SRe2L
    all_bn_weights = [[args.first_bn_multiplier] + [1.0] * (len(bn_hook) - 1) for bn_hook in BN_hooks]
    per_model_coverage = _resolve_per_model_values(
        args.bn_selection_coverage, len(recover_model_list), "--bn-selection-coverage")
    bn_selectors = [
        AdaptiveBNSelector(
            score_type=args.bn_score_type,
            selection_mode=args.bn_selection_mode,
            score_eps=args.bn_score_eps,
            selection_coverage=per_model_coverage[i],
            selection_topk=args.bn_selection_topk,
            selection_threshold=args.bn_selection_threshold,
            selection_min_layers=args.bn_selection_min_layers,
            selection_max_layers=args.bn_selection_max_layers,
        )
        for i in range(len(recover_model_list))
    ]
    bn_score_cache = [None for _ in BN_hooks]       # cached (scores, selected_idx) per teacher
    bn_score_active_count = [0 for _ in BN_hooks]   # non-skip BN iterations run per teacher
    for bn_hook in BN_hooks:
        for hook in bn_hook:
            hook.disable()
    bn_hooks_enabled = [False for _ in BN_hooks]

    start_index = args.start_index if is_first_ipc else 0
    scaler = torch.amp.GradScaler('cuda', enabled=args.use_amp)

    for kk in range(start_index, args.ncls, batch_size):
        print(f"currently processing label from {kk} to {min(kk + batch_size, args.ncls)}")
        targets = targets_all[kk:min(kk + batch_size, args.ncls)].to(device)

        if args.initialisation_method == "Gaussian":
            init_input_size = args.input_size_lis[0]
            inputs = torch.randn((targets.shape[0], 3, init_input_size, init_input_size),
                                 requires_grad=True, device=device, dtype=torch.float)
        else:
            inputs, orig_patch = utils_re.initialize_patch_data(kk, min(kk + batch_size, args.ncls), args, ipc_id)
        lim_0, lim_1 = args.jitter, args.jitter

        iteration_all = sum(args.optimization_budgets)
        bn_skip_start = int(args.bn_skip_ratio_start * iteration_all)
        bn_skip_end = int(args.bn_skip_ratio_end * iteration_all)

        lr_scheduler = utils_re.lr_cosine_policy(args.lr, 0, iteration_all)
        criterion = nn.CrossEntropyLoss().to(device)

        index = 0
        recover_model_counter = 0
        start_input_size = args.input_size_lis[index]
        aug_input_size = args.input_size if start_input_size == args.input_size else start_input_size
        aug_function = transforms.Compose([
            transforms.RandomResizedCrop(aug_input_size, scale=(args.scale_min, 1.0)),
            transforms.RandomHorizontalFlip(),
        ])
        curr_iter = 0
        for iteration_per_layer in args.optimization_budgets:
            optimizer = optim.Adam([{'params': [inputs], 'lr': args.lr}], betas=[0.5, 0.9], eps=1e-8)

            for iteration in range(iteration_per_layer):
                skip_bn = (bn_skip_start <= curr_iter < bn_skip_end)
                if skip_bn and args.bn_skip_teacher_mode == "fixed":
                    curr_model_idx = fixed_teacher_idx
                else:
                    curr_model_idx = recover_model_counter
                    recover_model_counter = (recover_model_counter + 1) % len(recover_model_list)

                curr_recover_model = recover_model_list[curr_model_idx]
                curr_recover_model_name = recover_model_name_list[curr_model_idx]
                BN_hook = BN_hooks[curr_model_idx]
                bn_rescale = all_bn_weights[curr_model_idx]

                lr_scheduler(optimizer, curr_iter, curr_iter)

                inputs_jit = aug_function(inputs) if args.apply_data_augmentation else inputs
                off1 = random.randint(0, lim_0)
                off2 = random.randint(0, lim_1)
                inputs_jit = torch.roll(inputs_jit, shifts=(off1, off2), dims=(2, 3))

                optimizer.zero_grad()

                # BN hooks are only attached while the BN loss is active
                if skip_bn and bn_hooks_enabled[curr_model_idx]:
                    for hook in BN_hook:
                        hook.disable()
                    bn_hooks_enabled[curr_model_idx] = False
                elif (not skip_bn) and (not bn_hooks_enabled[curr_model_idx]):
                    for hook in BN_hook:
                        hook.enable()
                    bn_hooks_enabled[curr_model_idx] = True

                with torch.amp.autocast(device_type='cuda', enabled=args.use_amp):
                    outputs_recover = curr_recover_model(inputs_jit)
                    loss_ce = criterion(outputs_recover, targets)

                    if skip_bn:
                        loss = loss_ce
                        loss_BN = loss_ce.new_zeros(1)
                        selected_idx = []
                        bn_scores = {}
                    else:
                        bn_selector = bn_selectors[curr_model_idx]
                        active_count = bn_score_active_count[curr_model_idx]
                        reuse_cache = (
                            args.bn_score_interval > 1
                            and bn_score_cache[curr_model_idx] is not None
                            and active_count % args.bn_score_interval != 0
                        )
                        if reuse_cache:
                            bn_scores, selected_idx = bn_score_cache[curr_model_idx]
                        else:
                            bn_scores = bn_selector.compute_scores(BN_hook)
                            selected_idx = bn_selector.select_layers(bn_scores)
                            bn_score_cache[curr_model_idx] = (bn_scores, selected_idx)
                        bn_score_active_count[curr_model_idx] += 1

                        # rescale so the BN loss keeps the magnitude of matching all layers
                        n_total_layers = len(BN_hook)
                        n_selected_layers = len(selected_idx)
                        compensation = (n_total_layers / n_selected_layers) if n_selected_layers < n_total_layers else 1.0
                        loss_BN = compensation * sum(
                            BN_hook[idx].r_feature * bn_rescale[idx] for idx in selected_idx
                        )
                        loss = args.r_bn * loss_BN + loss_ce

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                inputs.data = utils_re.clip(inputs.data, args)

                if curr_iter % args.print_every == 0:
                    print(f"------------iteration {curr_iter}----------")
                    print(f"Model: {curr_recover_model_name}, total loss: {loss.item():.4f}, "
                          f"CE loss: {loss_ce.item():.4f}, BN loss: {loss_BN.item():.4f}"
                          + (" [BN SKIPPED]" if skip_bn else ""))
                    if not skip_bn:
                        meta = bn_selectors[curr_model_idx].summarize_selection(bn_scores, selected_idx)
                        print(f"[BN Selection] selected {meta['selected_layers']}/{meta['total_layers']} layers, "
                              f"coverage {meta['achieved_coverage']:.3f} "
                              f"(target {bn_selectors[curr_model_idx].selection_coverage:.3f}), "
                              f"compensation {compensation:.3f}")
                curr_iter += 1
            index += 1
            inputs = inputs.detach()
            if curr_iter == iteration_all:
                continue
            # next stage: resize, then add the data residual from the initial patch
            curr_size = args.input_size_lis[index]
            if curr_size != start_input_size:
                inputs = F.interpolate(inputs, size=(curr_size, curr_size), mode='bilinear', align_corners=False)
                start_input_size = curr_size
                aug_input_size = args.input_size if start_input_size == args.input_size else start_input_size
                aug_function = transforms.Compose([
                    transforms.RandomResizedCrop(aug_input_size, scale=(args.scale_min, 1.0)),
                    transforms.RandomHorizontalFlip(),
                ])
            if curr_size != orig_patch.shape[2]:
                patch_resize = F.interpolate(orig_patch, size=(curr_size, curr_size), mode='bilinear', align_corners=False)
            else:
                patch_resize = orig_patch
            inputs = args.alpha * inputs + (1 - args.alpha) * patch_resize
            inputs.requires_grad = True

        if args.store_best_images:
            best_inputs = utils_re.denormalize(inputs.data.clone(), args)
            save_images(args, best_inputs, targets, ipc_id)

        optimizer.state = collections.defaultdict(dict)
        torch.cuda.empty_cache()


def save_images(args, images, targets, ipc_id):
    for id in range(images.shape[0]):
        class_id = targets[id].item() if targets.ndimension() == 1 else targets[id].argmax().item()
        dir_path_png = '{}/new{:03d}'.format(args.syn_data_path, class_id)
        os.makedirs(dir_path_png, exist_ok=True)
        place_to_store_png = dir_path_png + '/class{:03d}_id{:03d}.png'.format(class_id, ipc_id)
        image_np = images[id].data.cpu().numpy().transpose((1, 2, 0))
        Image.fromarray((image_np * 255).astype(np.uint8)).save(place_to_store_png)


def parse_args():
    parser = argparse.ArgumentParser("SODA recover")
    # Overall
    parser.add_argument('--dataset-name', type=str, required=True,
                        choices=['cifar100', 'tiny_imagenet', 'imagenet-nette', 'imagewoof', 'imagenet1k'])
    parser.add_argument('--exp-name', type=str, required=True)
    parser.add_argument('--apply-data-augmentation', action='store_true')
    parser.add_argument('--start-index', type=int, default=0,
                        help='first class to synthesize (only for the first ipc)')
    parser.add_argument('--teacher-model-list', nargs='+', type=str, default=['ResNet18'],
                        help='offline: checkpoint paths (architecture parsed from the file name); '
                             'online: torchvision model names (imagenet1k only)')
    parser.add_argument('--pretrained-model-type', type=str, required=True, choices=['offline', 'online'])
    parser.add_argument('--input-size-lis', nargs='+', type=int, required=True,
                        help='image resolution of each optimisation stage')
    parser.add_argument('--optimization-budgets', nargs='+', type=int, required=True,
                        help='iterations of each optimisation stage')
    parser.add_argument('--alpha', type=float, default=0.5,
                        help='data-residual weight between stages')
    # Directories
    parser.add_argument('--syn-data-path', type=str, required=True)
    parser.add_argument('--patch-dir', type=str, default=None)
    parser.add_argument('--initialisation-method', type=str, default="Patches", choices=["Gaussian", "Patches"])
    parser.add_argument('--patch-diff', type=str, default="medium",
                        help='sub-directory of --patch-dir holding the initial patches')
    parser.add_argument('--store-best-images', action='store_true')
    # Optimisation
    parser.add_argument('--batch-size', type=int, default=100, help='classes optimised together')
    parser.add_argument('--lr', type=float, default=0.25)
    parser.add_argument('--jitter', default=4, type=int)
    parser.add_argument('--scale-min', type=float, default=0.08,
                        help='min scale of RandomResizedCrop applied to the images')
    parser.add_argument('--r-bn', type=float, default=0.01)
    parser.add_argument('--first-bn-multiplier', type=float, default=10.)
    parser.add_argument('--no-amp', dest='use_amp', action='store_false', help='disable mixed precision')
    parser.set_defaults(use_amp=True)
    parser.add_argument('--print-every', type=int, default=100)
    # BN-skip window
    parser.add_argument('--bn-skip-ratio-start', type=float, default=0.0,
                        help='start of the iteration-ratio window in which the BN loss is dropped')
    parser.add_argument('--bn-skip-ratio-end', type=float, default=0.6,
                        help='end of the iteration-ratio window in which the BN loss is dropped')
    parser.add_argument('--bn-skip-fix-model-idx', type=int, default=None,
                        help='index into --teacher-model-list of the teacher used inside the window '
                             '(default: the ResNet-18 teacher)')
    parser.add_argument('--bn-skip-teacher-mode', type=str, default='fixed', choices=['fixed', 'un-fixed'],
                        help='fixed: one teacher inside the window; un-fixed: keep rotating teachers')
    # Adaptive BN-layer selection
    parser.add_argument('--bn-score-type', type=str, default='mismatch_only',
                        choices=['mismatch_only', 'mean_only', 'variance_only',
                                 'mismatch_x_energy', 'mismatch_x_activation_var'])
    parser.add_argument('--bn-selection-mode', type=str, default='coverage',
                        choices=['all', 'topk', 'coverage', 'threshold', 'adaptive_coverage'])
    parser.add_argument('--bn-selection-coverage', nargs='+', type=float, default=[0.5],
                        help='coverage target; 1 value for all teachers or one per teacher')
    parser.add_argument('--bn-selection-topk', type=int, default=None, help='layers kept in topk mode')
    parser.add_argument('--bn-selection-threshold', type=float, default=None, help='score threshold in threshold mode')
    parser.add_argument('--bn-score-eps', type=float, default=1e-5)
    parser.add_argument('--bn-score-interval', type=int, default=5,
                        help='recompute the BN scores every N active BN iterations of a teacher')
    parser.add_argument('--bn-selection-min-layers', type=int, default=1)
    parser.add_argument('--bn-selection-max-layers', type=int, default=None)
    # IPC
    parser.add_argument("--ipc-start", default=0, type=int)
    parser.add_argument("--ipc-end", default=50, type=int)
    parser.add_argument('--seed', type=int, default=None,
                        help='seed python `random` (jitter offsets); default: unseeded')
    args = parser.parse_args()

    if args.bn_selection_topk is not None and args.bn_selection_topk < 1:
        raise ValueError("--bn-selection-topk must be >= 1")
    if any((v < 0.0 or v > 1.0) for v in args.bn_selection_coverage):
        raise ValueError("--bn-selection-coverage values must be in [0, 1]")
    if len(args.bn_selection_coverage) not in (1, len(args.teacher_model_list)):
        raise ValueError(f"--bn-selection-coverage must provide 1 or {len(args.teacher_model_list)} values")
    if args.bn_selection_min_layers < 1:
        raise ValueError("--bn-selection-min-layers must be >= 1")
    if args.bn_selection_max_layers is not None and args.bn_selection_max_layers < args.bn_selection_min_layers:
        raise ValueError("--bn-selection-max-layers must be >= --bn-selection-min-layers")
    if len(args.input_size_lis) != len(args.optimization_budgets):
        raise ValueError("--input-size-lis and --optimization-budgets must have the same length")

    args.syn_data_path = os.path.join(args.syn_data_path, args.exp_name)
    os.makedirs(args.syn_data_path, exist_ok=True)

    if args.dataset_name == 'cifar100':
        args.mean_norm = [0.5071, 0.4867, 0.4408]
        args.std_norm = [0.2675, 0.2565, 0.2761]
        args.ncls, args.jitter, args.input_size = 100, 4, 32
    elif args.dataset_name == 'tiny_imagenet':
        args.mean_norm = [0.485, 0.456, 0.406]
        args.std_norm = [0.229, 0.224, 0.225]
        args.ncls, args.jitter, args.input_size = 200, 4, 64
    else:
        args.mean_norm = [0.485, 0.456, 0.406]
        args.std_norm = [0.229, 0.224, 0.225]
        args.ncls = 1000 if args.dataset_name == 'imagenet1k' else 10
        args.jitter, args.input_size = 32, 224
    return args


if __name__ == '__main__':
    args = parse_args()
    print(args)
    if not torch.cuda.is_available():
        raise RuntimeError("recover needs a GPU")
    device = 'cuda'

    for ipc_id in range(args.ipc_start, args.ipc_end):
        print('ipc = ', ipc_id)
        if args.seed is not None:
            random.seed(args.seed + ipc_id)
        torch.cuda.empty_cache()
        get_images(args, device, ipc_id, is_first_ipc=(ipc_id == args.ipc_start))
