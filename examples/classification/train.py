import copy
import os, logging, csv, numpy as np, wandb
import time
from tqdm import tqdm
import torch, torch.nn as nn
import torch.nn.functional as F
from torch import distributed as dist
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.tensorboard import SummaryWriter
from openpoints.utils import set_random_seed, save_checkpoint, load_checkpoint, resume_checkpoint, setup_logger_dist, \
    cal_model_parm_nums, Wandb
from openpoints.utils import AverageMeter, ConfusionMatrix, get_mious
from openpoints.dataset import build_dataloader_from_cfg
from openpoints.transforms import build_transforms_from_cfg
from openpoints.optim import build_optimizer_from_cfg
from openpoints.scheduler import build_scheduler_from_cfg
# from openpoints.loss import build_criterion_from_cfg
from openpoints.models import build_model_from_cfg
from openpoints.models.layers import furthest_point_sample, fps
from examples.classification.train_pointwolf_utils import train_one_epoch_pointwolf, train_one_epoch_rsmix, train_one_epoch_wolfmix
from openpoints.dataset.scanobjectnn_c.scanobjectnn_c import ScanObjectNNC


SCANOBJECTNN_C_CORRUPTIONS = [
    'clean',
    'scale',
    'jitter',
    'rotate',
    'dropout_global',
    'dropout_local',
    'add_global',
    'add_local',
]


def get_features_by_keys(input_features_dim, data):
    if input_features_dim == 3:
        features = data['pos']
    elif input_features_dim == 4:
        features = torch.cat(
            (data['pos'], data['heights']), dim=-1)
    else:
        raise NotImplementedError(f'Unsupported input_features_dim: {input_features_dim}')
    return features.transpose(1, 2).contiguous()


def write_to_csv(oa, macc, accs, best_epoch, cfg, write_header=True):
    accs_table = [f'{item:.2f}' for item in accs]
    header = ['method', 'OA', 'mAcc'] + \
        cfg.classes + ['best_epoch', 'log_path', 'wandb link']
    data = [cfg.exp_name, f'{oa:.3f}', f'{macc:.2f}'] + accs_table + [
        str(best_epoch), cfg.run_dir, wandb.run.get_url() if cfg.wandb.use_wandb else '-']
    with open(cfg.csv_path, 'a', encoding='UTF8', newline='') as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)
        writer.writerow(data)
        f.close()


def print_cls_results(oa, macc, accs, epoch, cfg):
    s = f'\nClasses\tAcc\n'
    for name, acc_tmp in zip(cfg.classes, accs):
        s += '{:10}: {:3.2f}%\n'.format(name, acc_tmp)
    s += f'E@{epoch}\tOA: {oa:3.2f}\tmAcc: {macc:3.2f}\n'
    logging.info(s)


def _model_module(model):
    return model.module if hasattr(model, 'module') else model


def _cfg_in_channels(cfg):
    return cfg.model.get('in_channels', cfg.model.encoder_args.in_channels)


def _prepare_points(points, npoints, resample_if_needed=True):
    num_curr_pts = points.shape[1]
    if resample_if_needed and num_curr_pts > npoints:  # point resampling strategy
        if npoints == 1024:
            point_all = 1200
        elif npoints == 4096:
            point_all = 4800
        elif npoints == 8192:
            point_all = 8192
        else:
            raise NotImplementedError()
        if points.size(1) < point_all:
            point_all = points.size(1)
        fps_idx = furthest_point_sample(
            points[:, :, :3].contiguous(), point_all).to(points.device)
        fps_idx = fps_idx[:, np.random.choice(
            point_all, npoints, False)]
        points = torch.gather(
            points, 1, fps_idx.unsqueeze(-1).long().expand(-1, -1, points.shape[-1]))
    return points[:, :npoints].contiguous()


def _refresh_input_features(points, cfg):
    points = points.contiguous()
    in_channels = _cfg_in_channels(cfg)
    if in_channels >= 4 and points.shape[-1] >= 4:
        gravity_dim = cfg.datatransforms.kwargs.get('gravity_dim', 1) if cfg.get('datatransforms', None) is not None else 1
        heights = points[:, :, gravity_dim:gravity_dim + 1] - points[:, :, gravity_dim:gravity_dim + 1].amin(dim=1, keepdim=True)
        points = torch.cat((points[:, :, :3], heights, points[:, :, 4:]), dim=-1)
    return {
        'pos': points[:, :, :3].contiguous(),
        'x': points[:, :, :in_channels].transpose(1, 2).contiguous()
    }


def _sample_range(range_cfg, default, device):
    if range_cfg is None:
        range_cfg = default
    low, high = float(range_cfg[0]), float(range_cfg[1])
    return torch.empty(1, device=device).uniform_(low, high).item()


def _blend_corrupt_value(start_value, end_value, progress):
    if start_value is None:
        return end_value
    if end_value is None:
        return start_value
    try:
        if isinstance(start_value, (list, tuple)) and isinstance(end_value, (list, tuple)):
            return [float(s) + (float(e) - float(s)) * progress for s, e in zip(start_value, end_value)]
        return float(start_value) + (float(end_value) - float(start_value)) * progress
    except (TypeError, ValueError):
        return end_value if progress >= 1.0 else start_value


def _resolve_corrupt_cfg(corrupt_cfg, cfg, epoch):
    if corrupt_cfg is None:
        return None
    curriculum = corrupt_cfg.get('curriculum', None)
    if curriculum is None or not curriculum.get('enabled', False):
        return corrupt_cfg

    start_epoch = int(curriculum.get('start_epoch', cfg.start_epoch))
    end_epoch = int(curriculum.get('end_epoch', cfg.epochs))
    if end_epoch <= start_epoch:
        progress = 1.0
    else:
        progress = min(max((epoch - start_epoch) / float(end_epoch - start_epoch), 0.0), 1.0)

    resolved = dict(corrupt_cfg)
    start_cfg = curriculum.get('start', {})
    end_cfg = curriculum.get('end', {})
    for key in set(start_cfg.keys()) | set(end_cfg.keys()):
        resolved[key] = _blend_corrupt_value(
            start_cfg.get(key, corrupt_cfg.get(key, None)),
            end_cfg.get(key, corrupt_cfg.get(key, None)),
            progress
        )
    return resolved


def _local_region_mask(pos, ratio):
    batch_size, num_points, _ = pos.shape
    num_region_points = max(1, min(num_points, int(num_points * ratio)))
    center_idx = torch.randint(0, num_points, (batch_size,), device=pos.device)
    centers = pos[torch.arange(batch_size, device=pos.device), center_idx].unsqueeze(1)
    dist = torch.sum((pos - centers) ** 2, dim=-1)
    region_idx = torch.topk(dist, k=num_region_points, dim=1, largest=False)[1]
    mask = torch.zeros(batch_size, num_points, dtype=torch.bool, device=pos.device)
    mask.scatter_(1, region_idx, True)
    return mask, centers


def _rotate_pos(pos, angle, axis):
    cosval = torch.cos(torch.tensor(angle, device=pos.device, dtype=pos.dtype))
    sinval = torch.sin(torch.tensor(angle, device=pos.device, dtype=pos.dtype))
    rotated = pos.clone()
    if axis == 0:
        y, z = pos[:, :, 1].clone(), pos[:, :, 2].clone()
        rotated[:, :, 1] = y * cosval - z * sinval
        rotated[:, :, 2] = y * sinval + z * cosval
    elif axis == 1:
        x, z = pos[:, :, 0].clone(), pos[:, :, 2].clone()
        rotated[:, :, 0] = x * cosval + z * sinval
        rotated[:, :, 2] = -x * sinval + z * cosval
    else:
        x, y = pos[:, :, 0].clone(), pos[:, :, 1].clone()
        rotated[:, :, 0] = x * cosval - y * sinval
        rotated[:, :, 1] = x * sinval + y * cosval
    return rotated


def _corrupt_points(points, corrupt_cfg, cfg):
    if corrupt_cfg is None or not corrupt_cfg.get('enabled', False):
        return points
    if torch.rand(1, device=points.device).item() > corrupt_cfg.get('prob', 1.0):
        return points

    corruptions = corrupt_cfg.get('types', ['scale', 'jitter', 'dropout_global', 'add_global'])
    corruption = corruptions[int(torch.randint(0, len(corruptions), (1,), device=points.device).item())]
    corrupted = points.clone()
    pos = corrupted[:, :, :3]

    if corruption == 'scale':
        scale = _sample_range(corrupt_cfg.get('scale', None), [0.75, 1.25], points.device)
        pos.mul_(scale)
    elif corruption == 'jitter':
        sigma = float(corrupt_cfg.get('jitter_sigma', 0.01))
        clip = float(corrupt_cfg.get('jitter_clip', 0.05))
        pos.add_((torch.randn_like(pos) * sigma).clamp_(-clip, clip))
    elif corruption == 'rotate':
        max_angle = _sample_range(corrupt_cfg.get('rotate_angle', None), [0.0, 1.0], points.device)
        angle = torch.empty(1, device=points.device).uniform_(-max_angle, max_angle).item()
        gravity_dim = cfg.datatransforms.kwargs.get('gravity_dim', 1) if cfg.get('datatransforms', None) is not None else 1
        corrupted[:, :, :3] = _rotate_pos(pos, angle, gravity_dim)
    elif corruption == 'dropout_global':
        ratio = _sample_range(corrupt_cfg.get('dropout_ratio', None), [0.1, 0.4], points.device)
        drop_mask = torch.rand(points.shape[:2], device=points.device) < ratio
        random_idx = torch.randint(0, points.shape[1], points.shape[:2], device=points.device)
        replacement = torch.gather(corrupted, 1, random_idx.unsqueeze(-1).expand(-1, -1, points.shape[-1]))
        corrupted = torch.where(drop_mask.unsqueeze(-1), replacement, corrupted)
    elif corruption == 'dropout_local':
        ratio = _sample_range(corrupt_cfg.get('local_dropout_ratio', None), [0.05, 0.25], points.device)
        drop_mask, _ = _local_region_mask(pos, ratio)
        random_idx = torch.randint(0, points.shape[1], points.shape[:2], device=points.device)
        replacement = torch.gather(corrupted, 1, random_idx.unsqueeze(-1).expand(-1, -1, points.shape[-1]))
        corrupted = torch.where(drop_mask.unsqueeze(-1), replacement, corrupted)
    elif corruption == 'add_global':
        ratio = _sample_range(corrupt_cfg.get('add_ratio', None), [0.05, 0.2], points.device)
        add_mask = torch.rand(points.shape[:2], device=points.device) < ratio
        coord_min = pos.amin(dim=1, keepdim=True)
        coord_max = pos.amax(dim=1, keepdim=True)
        coord_range = (coord_max - coord_min).clamp_min(1e-6)
        random_pos = coord_min - 0.25 * coord_range + torch.rand_like(pos) * coord_range * 1.5
        corrupted[:, :, :3] = torch.where(add_mask.unsqueeze(-1), random_pos, pos)
    elif corruption == 'add_local':
        ratio = _sample_range(corrupt_cfg.get('local_add_ratio', None), [0.03, 0.15], points.device)
        add_mask, centers = _local_region_mask(pos, ratio)
        local_std = _sample_range(corrupt_cfg.get('local_add_std', None), [0.01, 0.05], points.device)
        coord_range = (pos.amax(dim=1, keepdim=True) - pos.amin(dim=1, keepdim=True)).mean(dim=-1, keepdim=True).clamp_min(1e-6)
        random_pos = centers + torch.randn_like(pos) * coord_range * local_std
        corrupted[:, :, :3] = torch.where(add_mask.unsqueeze(-1), random_pos, pos)
    else:
        logging.warning(f'Unknown point corruption {corruption}; using clean points for this batch.')
    return _refresh_input_features(corrupted, cfg)['x'].transpose(1, 2).contiguous()


def _kl_consistency_loss(student_logits, teacher_logits, temperature=1.0):
    temperature = max(float(temperature), 1e-6)
    student_log_prob = F.log_softmax(student_logits / temperature, dim=1)
    teacher_prob = F.softmax(teacher_logits.detach() / temperature, dim=1)
    return F.kl_div(student_log_prob, teacher_prob, reduction='batchmean') * (temperature ** 2)


def _forward_logits_and_stage_feature(model, data, stage_index=0):
    module = _model_module(model)
    if hasattr(module, 'encoder') and hasattr(module.encoder, 'forward_all_features') and hasattr(module, 'prediction'):
        _, feature_list = module.encoder.forward_all_features(data)
        global_feature = feature_list[-1]
        if global_feature.dim() == 3:
            global_feature = F.adaptive_max_pool1d(global_feature, 1).squeeze(dim=-1)
        logits = module.prediction(global_feature)

        feature_idx = min(stage_index + 2, len(feature_list) - 1)
        stage_feature = feature_list[feature_idx]
        if stage_feature.dim() == 3:
            stage_feature = F.adaptive_max_pool1d(stage_feature, 1).squeeze(dim=-1)
        return logits, stage_feature
    return model(data), None


def _feature_alignment_loss(clean_feature, corrupt_feature, mode='cosine'):
    if clean_feature is None or corrupt_feature is None:
        return None
    mode = str(mode).lower()
    clean_feature = clean_feature.detach()
    if mode == 'l2':
        return F.mse_loss(corrupt_feature, clean_feature)
    clean_feature = F.normalize(clean_feature, dim=1)
    corrupt_feature = F.normalize(corrupt_feature, dim=1)
    if mode == 'smooth_l1':
        return F.smooth_l1_loss(corrupt_feature, clean_feature)
    return (1.0 - torch.sum(clean_feature * corrupt_feature, dim=1)).mean()


def _build_model_input(points, cfg):
    in_channels = _cfg_in_channels(cfg)
    return {
        'pos': points[:, :, :3].contiguous(),
        'x': points[:, :, :in_channels].transpose(1, 2).contiguous(),
    }


def _tta_enabled(cfg):
    tta_cfg = cfg.get('tta', None)
    return tta_cfg is not None and bool(tta_cfg.get('enabled', False))


def _tta_method(cfg):
    if not _tta_enabled(cfg):
        return 'none'
    return str(cfg.tta.get('method', 'vote')).lower()


def _tta_split_kind(split):
    if split == 'clean':
        return 'clean'
    return split.split('_')[0]


def _tta_should_adapt(split, cfg):
    if not _tta_enabled(cfg):
        return False
    if split == 'clean' and bool(cfg.tta.get('skip_clean', True)):
        return False
    return True


def _tta_entropy_loss(logits):
    probs = F.softmax(logits, dim=1)
    log_probs = F.log_softmax(logits, dim=1)
    return -(probs * log_probs).sum(dim=1).mean()


def _tta_forward_logits_and_features(model, model_input):
    module = _model_module(model)
    if hasattr(module, 'encoder') and hasattr(module, 'prediction'):
        global_feat = module.encoder.forward_cls_feat(model_input)
        if isinstance(global_feat, (tuple, list)):
            global_feat = global_feat[0]
        logits = module.prediction(global_feat)
        return logits, global_feat
    logits = model(model_input)
    return logits, None


def _tta_refresh_input_features(points, cfg):
    points = points.contiguous()
    in_channels = _cfg_in_channels(cfg)
    if in_channels >= 4 and points.shape[-1] >= 4:
        gravity_dim = cfg.datatransforms_scanobjectnn_c.kwargs.get('gravity_dim', 1)
        heights = points[:, :, gravity_dim:gravity_dim + 1] - points[:, :, gravity_dim:gravity_dim + 1].amin(dim=1, keepdim=True)
        points = torch.cat((points[:, :, :3], heights, points[:, :, 4:]), dim=-1)
    return {
        'pos': points[:, :, :3].contiguous(),
        'x': points[:, :, :in_channels].transpose(1, 2).contiguous(),
    }


def _random_subset_points(points, keep_ratio):
    keep_n = max(32, min(points.shape[1], int(points.shape[1] * keep_ratio)))
    indices = []
    for _ in range(points.shape[0]):
        indices.append(torch.randperm(points.shape[1], device=points.device)[:keep_n])
    gather_idx = torch.stack(indices, dim=0)
    return torch.gather(points, 1, gather_idx.unsqueeze(-1).expand(-1, -1, points.shape[-1]))


def _tta_normalize_scores(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return values
    value_min = float(values.min())
    value_max = float(values.max())
    if value_max - value_min < 1e-12:
        return np.zeros_like(values)
    return (values - value_min) / (value_max - value_min)


def _tta_batch_index_points(points, idx):
    batch_indices = torch.arange(points.shape[0], device=points.device).view(-1, 1, 1).expand_as(idx)
    return points[batch_indices, idx, :]


def _tta_knn_info(points_xyz, k):
    k = max(1, min(int(k), points_xyz.shape[1] - 1))
    distances = torch.cdist(points_xyz, points_xyz)
    knn_dist, knn_idx = torch.topk(distances, k=k + 1, dim=-1, largest=False)
    return knn_idx[:, :, 1:], knn_dist[:, :, 1:]


def _tta_match_point_count(points, target_n):
    current_n = points.shape[1]
    if current_n == target_n:
        return points
    if current_n > target_n:
        return points[:, :target_n, :].contiguous()

    repeat = (target_n + current_n - 1) // current_n
    expanded = points.repeat(1, repeat, 1)
    return expanded[:, :target_n, :].contiguous()


def _tta_repair_cfg(cfg, split_kind):
    repair_cfg = cfg.tta.get('repair', None)
    if repair_cfg is None or not bool(repair_cfg.get('enabled', False)):
        return None
    branch = repair_cfg.get(split_kind, None)
    if branch is not None:
        return branch
    return repair_cfg.get('default', repair_cfg)


def _tta_repair_points(points, cfg):
    split_kind = _tta_split_kind(cfg.get('_tta_active_split', 'clean'))
    repair_cfg = _tta_repair_cfg(cfg, split_kind)
    if repair_cfg is None:
        return points

    repaired = points.clone()
    xyz = repaired[:, :, :3]
    knn_idx, knn_dist = _tta_knn_info(xyz, repair_cfg.get('k', 8))
    neighbor_xyz = _tta_batch_index_points(xyz, knn_idx)
    neighbor_mean = neighbor_xyz.mean(dim=2)
    mean_knn_dist = knn_dist.mean(dim=2)

    if split_kind == 'jitter':
        smooth_alpha = float(repair_cfg.get('smooth_alpha', 0.6))
        xyz = smooth_alpha * xyz + (1.0 - smooth_alpha) * neighbor_mean
    elif split_kind == 'add':
        keep_ratio = _sample_range(repair_cfg.get('keep_ratio', None), [0.8, 0.8], points.device)
        keep_n = max(64, min(xyz.shape[1], int(xyz.shape[1] * keep_ratio)))
        keep_idx = torch.topk(mean_knn_dist, k=keep_n, dim=1, largest=False)[1]
        repaired = torch.gather(repaired, 1, keep_idx.unsqueeze(-1).expand(-1, -1, repaired.shape[-1]))
        return repaired.contiguous()
    elif split_kind == 'dropout':
        target_n = int(repair_cfg.get('target_n', cfg.num_points))
        if repaired.shape[1] < target_n:
            add_n = target_n - repaired.shape[1]
            sample_idx = torch.randint(0, repaired.shape[1], (repaired.shape[0], add_n), device=points.device)
            dup_points = torch.gather(repaired, 1, sample_idx.unsqueeze(-1).expand(-1, -1, repaired.shape[-1]))
            dup_xyz = dup_points[:, :, :3]
            local_noise = mean_knn_dist.mean(dim=1, keepdim=True).unsqueeze(-1) * float(repair_cfg.get('dup_noise', 0.02))
            dup_points[:, :, :3] = dup_xyz + torch.randn_like(dup_xyz) * local_noise
            repaired = torch.cat([repaired, dup_points], dim=1)
        shrink_alpha = float(repair_cfg.get('smooth_alpha', 0.85))
        repaired_neighbor_mean = _tta_match_point_count(neighbor_mean, repaired.shape[1])
        repaired[:, :, :3] = shrink_alpha * repaired[:, :, :3] + (1.0 - shrink_alpha) * repaired_neighbor_mean
        return repaired.contiguous()
    elif split_kind == 'rotate':
        smooth_alpha = float(repair_cfg.get('smooth_alpha', 0.9))
        xyz = smooth_alpha * xyz + (1.0 - smooth_alpha) * neighbor_mean

    repaired[:, :, :3] = xyz
    return repaired.contiguous()


def _tta_feature_distance_scores(feature_list):
    if not feature_list:
        return None
    flattened = [feat.detach().reshape(feat.shape[0], -1) for feat in feature_list]
    mean_feature = torch.stack(flattened, dim=0).mean(dim=0)
    distances = []
    for feat in flattened:
        distances.append(float(torch.norm(feat - mean_feature, dim=1).mean().item()))
    return distances


def _tta_select_logits(logits_list, feature_list, topk, feature_score_weight=0.0):
    if not logits_list:
        raise ValueError('logits_list must not be empty')
    topk = max(1, min(int(topk), len(logits_list)))
    entropy_scores = [float(_tta_entropy_loss(logits).detach().item()) for logits in logits_list]
    combined_scores = _tta_normalize_scores(entropy_scores)
    if feature_list is not None and feature_score_weight > 0.0:
        feature_scores = _tta_feature_distance_scores(feature_list)
        combined_scores = combined_scores + float(feature_score_weight) * _tta_normalize_scores(feature_scores)
    best_indices = np.argsort(combined_scores)[:topk]
    selected = [logits_list[idx] for idx in best_indices]
    return torch.stack(selected, dim=0).mean(dim=0)


def _tta_vote_cfg(cfg, split_kind):
    tta_cfg = cfg.tta
    branch = tta_cfg.get(split_kind, None)
    if branch is not None:
        return branch
    default_branch = tta_cfg.get('default', None)
    return default_branch if default_branch is not None else tta_cfg


def _tta_vote_logits(model, points, cfg):
    split_kind = _tta_split_kind(cfg.get('_tta_active_split', 'clean'))
    vote_cfg = _tta_vote_cfg(cfg, split_kind)
    votes = max(int(vote_cfg.get('votes', cfg.tta.get('votes', 4))), 1)
    select_topk = int(vote_cfg.get('select_topk', cfg.tta.get('select_topk', votes)))
    feature_score_weight = float(vote_cfg.get('feature_score_weight', cfg.tta.get('feature_score_weight', 0.0)))
    jitter_sigma = float(vote_cfg.get('jitter_sigma', 0.0))
    jitter_clip = float(vote_cfg.get('jitter_clip', 0.0))
    scale_range = vote_cfg.get('scale_range', None)
    subset_ratio = vote_cfg.get('subset_ratio', None)
    rotate_angle = vote_cfg.get('rotate_angle', None)
    shrink = float(vote_cfg.get('shrink', 1.0))
    gravity_dim = cfg.datatransforms_scanobjectnn_c.kwargs.get('gravity_dim', 1)

    logits_list = []
    feature_list = []
    for vote_idx in range(votes):
        vote_points = points.clone()
        if vote_idx == 0:
            vote_points = _tta_repair_points(vote_points, cfg)
        if vote_idx > 0:
            vote_points = _tta_repair_points(vote_points, cfg)
            if subset_ratio is not None:
                keep_ratio = _sample_range(subset_ratio, [1.0, 1.0], points.device)
                vote_points = _random_subset_points(vote_points, keep_ratio)
            if scale_range is not None:
                scale = _sample_range(scale_range, [1.0, 1.0], points.device)
                vote_points[:, :, :3] = vote_points[:, :, :3] * scale
            if rotate_angle is not None:
                max_angle = _sample_range(rotate_angle, [0.0, 0.0], points.device)
                angle = torch.empty(1, device=points.device).uniform_(-max_angle, max_angle).item()
                vote_points[:, :, :3] = _rotate_pos(vote_points[:, :, :3], angle, gravity_dim)
            if shrink != 1.0:
                vote_points[:, :, :3] = vote_points[:, :, :3] * shrink
            if jitter_sigma > 0.0:
                noise = (torch.randn_like(vote_points[:, :, :3]) * jitter_sigma).clamp_(-jitter_clip, jitter_clip)
                vote_points[:, :, :3] = vote_points[:, :, :3] + noise
        logits, global_feat = _tta_forward_logits_and_features(model, _tta_refresh_input_features(vote_points, cfg))
        logits_list.append(logits)
        feature_list.append(global_feat)
    return _tta_select_logits(logits_list, feature_list, select_topk, feature_score_weight)


def _configure_tta_model(model, cfg):
    module = _model_module(model)
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)

    tta_params = []
    for layer in module.modules():
        if isinstance(layer, _BatchNorm):
            layer.train()
            if layer.weight is not None:
                layer.weight.requires_grad_(True)
                tta_params.append(layer.weight)
            if layer.bias is not None:
                layer.bias.requires_grad_(True)
                tta_params.append(layer.bias)
        elif isinstance(layer, nn.Dropout):
            layer.eval()
    return tta_params


def _build_tta_optimizer(model, cfg):
    params = _configure_tta_model(model, cfg)
    if not params:
        return None
    optimizer_name = str(cfg.tta.get('optimizer', 'adam')).lower()
    lr = float(cfg.tta.get('lr', 1e-4))
    weight_decay = float(cfg.tta.get('weight_decay', 0.0))
    if optimizer_name == 'sgd':
        return torch.optim.SGD(
            params,
            lr=lr,
            momentum=float(cfg.tta.get('momentum', 0.9)),
            weight_decay=weight_decay,
        )
    return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)


def _validate_scanobjectnnc_loader(testloader, model, cfg, split):
    cm = ConfusionMatrix(num_classes=cfg.num_classes)
    npoints = cfg.num_points
    pbar = tqdm(enumerate(testloader), total=testloader.__len__())
    tta_method = _tta_method(cfg)

    if not _tta_should_adapt(split, cfg):
        model.eval()
        for _, data in pbar:
            for key in data.keys():
                data[key] = data[key].cuda(non_blocking=True)
            target = data['y']
            points = _prepare_points(data['x'], npoints, resample_if_needed=False)
            logits = model(_build_model_input(points, cfg))
            cm.update(logits.argmax(dim=1), target)
    elif tta_method == 'vote':
        logging.info('Applying TTA(vote) on split %s', split)
        model.eval()
        cfg._tta_active_split = split
        for _, data in pbar:
            for key in data.keys():
                data[key] = data[key].cuda(non_blocking=True)
            target = data['y']
            points = _prepare_points(data['x'], npoints, resample_if_needed=False)
            with torch.no_grad():
                logits = _tta_vote_logits(model, points, cfg)
            cm.update(logits.argmax(dim=1), target)
        if '_tta_active_split' in cfg:
            del cfg['_tta_active_split']
    else:
        logging.info('Applying TTA(%s) on split %s', tta_method, split)
        module = _model_module(model)
        state_backup = copy.deepcopy(module.state_dict())
        tta_steps = max(int(cfg.tta.get('steps', 1)), 1)
        episodic = bool(cfg.tta.get('episodic', True))
        optimizer = None if episodic else _build_tta_optimizer(model, cfg)
        if not episodic and optimizer is None:
            logging.warning('TTA requested but no BatchNorm affine parameters were found; fall back to standard evaluation.')
            model.eval()
        for _, data in pbar:
            if episodic:
                module.load_state_dict(state_backup, strict=True)
                optimizer = _build_tta_optimizer(model, cfg)
            for key in data.keys():
                data[key] = data[key].cuda(non_blocking=True)
            target = data['y']
            points = _prepare_points(data['x'], npoints, resample_if_needed=False)
            model_input = _build_model_input(points, cfg)

            if optimizer is not None:
                with torch.enable_grad():
                    for _ in range(tta_steps):
                        optimizer.zero_grad()
                        logits = model(model_input)
                        loss = _tta_entropy_loss(logits)
                        loss.backward()
                        optimizer.step()

            with torch.no_grad():
                logits = model(model_input)
            cm.update(logits.argmax(dim=1), target)

        module.load_state_dict(state_backup, strict=True)
        model.eval()

    tp, count = cm.tp, cm.count
    macc, overallacc, accs = cm.cal_acc(tp, count)
    return {'acc': overallacc}


def _supports_scanobjectnnc_eval(cfg):
    return cfg.get('datatransforms_scanobjectnn_c', None) is not None


def _corrupt_eval_freq(cfg):
    if not _supports_scanobjectnnc_eval(cfg):
        return 0
    return int(cfg.get('corrupt_val_freq', 20))


def _select_train_epoch_fn(cfg):
    if cfg.get('pointwolf', None) is not None:
        return train_one_epoch_pointwolf
    if cfg.get('rsmix_params', None) is not None:
        return train_one_epoch_rsmix
    if cfg.get('wolfmix', None) is not None:
        return train_one_epoch_wolfmix
    return train_one_epoch


def _selection_score(clean_oa, corrupt_metrics, cfg):
    best_metric = str(cfg.get('best_metric', 'clean')).lower()
    if best_metric == 'corrupt_moa':
        return float('-inf') if corrupt_metrics is None else float(corrupt_metrics['mOA'])
    if best_metric == 'joint':
        joint_weight = float(cfg.get('best_metric_joint_weight', 1.0))
        corrupt_moa = 0.0 if corrupt_metrics is None else float(corrupt_metrics['mOA'])
        return float(clean_oa) + joint_weight * corrupt_moa
    return float(clean_oa)


def _log_corrupt_metrics(writer, corrupt_metrics, epoch):
    if writer is None or corrupt_metrics is None:
        return
    writer.add_scalar('corrupt/mOA', corrupt_metrics['mOA'], epoch)
    for corruption, value in corrupt_metrics['per_corruption'].items():
        writer.add_scalar(f'corrupt/{corruption}', value, epoch)


def _write_corrupt_results(path, epoch, metrics):
    if path is None:
        return
    out_path = os.path.join(path, 'outcorruption.txt')
    with open(out_path, 'a') as file:
        file.write(f"epoch: {epoch}\n")
        for corruption, value in metrics['per_corruption'].items():
            record = {'corruption': corruption, 'level': 'Overall', 'OA': round(value, 3)}
            file.write(f"{record}\n")
        file.write(f"{{'mOA': {round(metrics['mOA'], 3)}}}\n")


@torch.no_grad()
def validate_scanobjectnnc(split, model, cfg):
    data_transform = build_transforms_from_cfg('val', cfg.datatransforms_scanobjectnn_c)
    testloader = torch.utils.data.DataLoader(
        ScanObjectNNC(split=split, transform=data_transform),
        num_workers=int(cfg.dataloader.num_workers),
        batch_size=cfg.get('val_batch_size', cfg.batch_size),
        shuffle=False,
        drop_last=False
    )
    return _validate_scanobjectnnc_loader(testloader, model, cfg, split)


@torch.no_grad()
def evaluate_scanobjectnnc(model, cfg, epoch=0, path=None):
    per_corruption = {}
    for corruption_type in SCANOBJECTNN_C_CORRUPTIONS:
        scores = []
        levels = [None] if corruption_type == 'clean' else range(5)
        for level in levels:
            split = 'clean' if level is None else f'{corruption_type}_{level}'
            test_perf = validate_scanobjectnnc(split=split, model=model, cfg=cfg)
            scores.append(float(test_perf['acc']))
        per_corruption[corruption_type] = sum(scores) / len(scores)
    corrupt_only = [per_corruption[name] for name in SCANOBJECTNN_C_CORRUPTIONS if name != 'clean']
    metrics = {
        'clean': per_corruption['clean'],
        'mOA': sum(corrupt_only) / len(corrupt_only),
        'per_corruption': per_corruption,
    }
    logging.info(
        'ScanObjectNN-C @E%s clean %.3f mOA %.3f',
        epoch,
        metrics['clean'],
        metrics['mOA']
    )
    _write_corrupt_results(path, epoch, metrics)
    return metrics


def testscanobjectnnc(model, path, cfg):
    ckpt = torch.load(path, map_location='cpu')
    model.load_state_dict(ckpt['model'])
    epoch = ckpt['epoch']
    return evaluate_scanobjectnnc(model, cfg, epoch=epoch, path=cfg.run_dir)


def main(gpu, cfg, profile=False):
    if cfg.distributed:
        if cfg.mp:
            cfg.rank = gpu
        dist.init_process_group(backend=cfg.dist_backend,
                                init_method=cfg.dist_url,
                                world_size=cfg.world_size,
                                rank=cfg.rank)
        dist.barrier()
    # logger
    setup_logger_dist(cfg.log_path, cfg.rank, name=cfg.dataset.common.NAME)
    if cfg.rank == 0 :
        Wandb.launch(cfg, cfg.wandb.use_wandb)
        writer = SummaryWriter(log_dir=cfg.run_dir)
    else:
        writer = None
    set_random_seed(cfg.seed + cfg.rank, deterministic=cfg.deterministic)
    torch.backends.cudnn.enabled = True
    logging.info(cfg)

    if not cfg.model.get('criterion_args', False):
        cfg.model.criterion_args = cfg.criterion_args
    model = build_model_from_cfg(cfg.model).to(cfg.rank)
    model_size = cal_model_parm_nums(model)
    logging.info(model)
    logging.info('Number of params: %.4f M' % (model_size / 1e6))
    # criterion = build_criterion_from_cfg(cfg.criterion_args).cuda()
    if cfg.model.get('in_channels', None) is None:
        cfg.model.in_channels = cfg.model.encoder_args.in_channels

    if cfg.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        logging.info('Using Synchronized BatchNorm ...')
    if cfg.distributed:
        torch.cuda.set_device(gpu)
        model = nn.parallel.DistributedDataParallel(
            model.cuda(), device_ids=[cfg.rank], output_device=cfg.rank)
        logging.info('Using Distributed Data parallel ...')

    # optimizer & scheduler
    optimizer = build_optimizer_from_cfg(model, lr=cfg.lr, **cfg.optimizer)
    scheduler = build_scheduler_from_cfg(cfg, optimizer)

    # build dataset
    val_loader = build_dataloader_from_cfg(cfg.get('val_batch_size', cfg.batch_size),
                                           cfg.dataset,
                                           cfg.dataloader,
                                           datatransforms_cfg=cfg.datatransforms,
                                           split='val',
                                           distributed=cfg.distributed
                                           )
    logging.info(f"length of validation dataset: {len(val_loader.dataset)}")
    test_loader = build_dataloader_from_cfg(cfg.get('val_batch_size', cfg.batch_size),
                                            cfg.dataset,
                                            cfg.dataloader,
                                            datatransforms_cfg=cfg.datatransforms,
                                            split='test',
                                            distributed=cfg.distributed
                                            )
    num_classes = val_loader.dataset.num_classes if hasattr(
        val_loader.dataset, 'num_classes') else None
    num_points = val_loader.dataset.num_points if hasattr(
        val_loader.dataset, 'num_points') else None
    if num_classes is not None:
        assert cfg.num_classes == num_classes
    logging.info(f"number of classes of the dataset: {num_classes}, "
                 f"number of points sampled from dataset: {num_points}, "
                 f"number of points as model input: {cfg.num_points}")
    cfg.classes = cfg.get('classes', None) or val_loader.dataset.classes if hasattr(
        val_loader.dataset, 'classes') else None or np.range(num_classes)
    validate_fn = eval(cfg.get('val_fn', 'validate'))

    # optionally resume from a checkpoint
    if cfg.pretrained_path is not None:
        if cfg.mode == 'resume':
            resume_checkpoint(cfg, model, optimizer, scheduler,
                              pretrained_path=cfg.pretrained_path)
            macc, oa, accs, cm = validate_fn(model, val_loader, cfg)
            print_cls_results(oa, macc, accs, cfg.start_epoch, cfg)
        else:
            if cfg.mode == 'test':
                # test mode
                epoch, best_val = load_checkpoint(
                    model, pretrained_path=cfg.pretrained_path)
                macc, oa, accs, cm = validate_fn(model, test_loader, cfg)
                print_cls_results(oa, macc, accs, epoch, cfg)
                return True
            elif cfg.mode == 'val':
                # validation mode
                epoch, best_val = load_checkpoint(model, cfg.pretrained_path)
                macc, oa, accs, cm = validate_fn(model, val_loader, cfg)
                print_cls_results(oa, macc, accs, epoch, cfg)
                return True
            elif cfg.mode == 'finetune':
                # finetune the whole model
                logging.info(f'Finetuning from {cfg.pretrained_path}')
                load_checkpoint(model, cfg.pretrained_path)
            elif cfg.mode == 'finetune_encoder':
                # finetune the whole model
                logging.info(f'Finetuning from {cfg.pretrained_path}')
                load_checkpoint(model.encoder, cfg.pretrained_path)
            elif cfg.mode == 'scanobjectnnc':
                logging.info(f'Evaluating ScanObjectNN-C from {cfg.pretrained_path}')
                testscanobjectnnc(model=model, path=cfg.pretrained_path, cfg=cfg)
                if writer is not None:
                    writer.close()
                if cfg.distributed:
                    dist.destroy_process_group()
                return True
    else:
        logging.info('Training from scratch')
    train_loader = build_dataloader_from_cfg(cfg.batch_size,
                                             cfg.dataset,
                                             cfg.dataloader,
                                             datatransforms_cfg=cfg.datatransforms,
                                             split='train',
                                             distributed=cfg.distributed,
                                             )
    logging.info(f"length of training dataset: {len(train_loader.dataset)}")

    # ===> start training
    val_macc, val_oa, val_accs, best_val, macc_when_best, best_epoch = 0., 0., [], 0., 0., 0
    best_score, best_corrupt_moa = float('-inf'), 0.
    train_epoch_fn = _select_train_epoch_fn(cfg)
    corrupt_eval_freq = _corrupt_eval_freq(cfg)
    model.zero_grad()
    train_time_total=0
    test_time_total=0
    for epoch in range(cfg.start_epoch, cfg.epochs + 1):
        if cfg.distributed:
            train_loader.sampler.set_epoch(epoch)
        if hasattr(train_loader.dataset, 'epoch'):
            train_loader.dataset.epoch = epoch - 1
        train_time_start = time.time()
        train_loss, train_macc, train_oa, _, _ = \
            train_epoch_fn(model, train_loader,
                           optimizer, scheduler, epoch, cfg)
        train_time_end = time.time()

        if epoch > 5:
            train_time_total = train_time_total + (train_time_end - train_time_start)
            logging.info(f'epoch:{epoch}, training time: {train_time_total}, epochs: {epoch-5}, ave time:{train_time_total/(epoch-5)}')


        test_time_start = time.time()
        corrupt_metrics = None
        if corrupt_eval_freq > 0 and epoch % corrupt_eval_freq == 0:
            corrupt_metrics = evaluate_scanobjectnnc(model, cfg, epoch=epoch, path=cfg.run_dir)
        is_best = False
        if epoch % cfg.val_freq == 0:
            val_macc, val_oa, val_accs, val_cm = validate_fn(
                model, val_loader, cfg)
            candidate_score = _selection_score(val_oa, corrupt_metrics, cfg)
            is_best = candidate_score > best_score
            if is_best:
                best_score = candidate_score
                best_val = val_oa
                macc_when_best = val_macc
                best_corrupt_moa = 0. if corrupt_metrics is None else corrupt_metrics['mOA']
                best_epoch = epoch
                logging.info(f'Find a better ckpt @E{epoch}')
                print_cls_results(val_oa, val_macc, val_accs, epoch, cfg)
        test_time_end = time.time()
        if epoch > 5:
            test_time_total = test_time_total + (test_time_end - test_time_start)
            logging.info(f'epoch:{epoch}, testing time: {test_time_total}, epochs: {epoch-5}, ave time:{test_time_total/(epoch-5)}')


        lr = optimizer.param_groups[0]['lr']
        logging.info(f'Epoch {epoch} LR {lr:.6f} '
                     f'train_oa {train_oa:.2f}, val_oa {val_oa:.2f}, best val oa {best_val:.2f}')
        if writer is not None:
            writer.add_scalar('train_loss', train_loss, epoch)
            writer.add_scalar('train_oa', train_macc, epoch)
            writer.add_scalar('lr', lr, epoch)
            writer.add_scalar('val_oa', val_oa, epoch)
            writer.add_scalar('mAcc_when_best', macc_when_best, epoch)
            writer.add_scalar('best_val', best_val, epoch)
            writer.add_scalar('best_score', best_score, epoch)
            writer.add_scalar('best_corrupt_mOA', best_corrupt_moa, epoch)
            writer.add_scalar('epoch', epoch, epoch)
            _log_corrupt_metrics(writer, corrupt_metrics, epoch)

        if cfg.sched_on_epoch:
            scheduler.step(epoch)
        if cfg.rank == 0:
            save_checkpoint(cfg, model, epoch, optimizer, scheduler,
                            additioanl_dict={
                                'best_val': best_val,
                                'best_score': best_score,
                                'best_corrupt_mOA': best_corrupt_moa,
                            },
                            is_best=is_best
                            )
    # test the last epoch
    test_macc, test_oa, test_accs, test_cm = validate(model, test_loader, cfg)
    print_cls_results(test_oa, test_macc, test_accs, best_epoch, cfg)
    if writer is not None:
        writer.add_scalar('test_oa', test_oa, epoch)
        writer.add_scalar('test_macc', test_macc, epoch)

    # test the best validataion model
    best_epoch, _ = load_checkpoint(model, pretrained_path=os.path.join(
        cfg.ckpt_dir, f'{cfg.run_name}_ckpt_best.pth'))
    test_macc, test_oa, test_accs, test_cm = validate(model, test_loader, cfg)
    if writer is not None:
        writer.add_scalar('test_oa', test_oa, best_epoch)
        writer.add_scalar('test_macc', test_macc, best_epoch)
    print_cls_results(test_oa, test_macc, test_accs, best_epoch, cfg)

    if _supports_scanobjectnnc_eval(cfg):
        best_ckpt_path = os.path.join(cfg.ckpt_dir, f'{cfg.run_name}_ckpt_best.pth')
        last_ckpt_path = os.path.join(cfg.ckpt_dir, f'{cfg.run_name}_ckpt_latest.pth')
        testscanobjectnnc(model=model, path=best_ckpt_path, cfg=cfg)
        testscanobjectnnc(model=model, path=last_ckpt_path, cfg=cfg)

    if writer is not None:
        writer.close()
    if cfg.distributed:
        dist.destroy_process_group()

def train_one_epoch(model, train_loader, optimizer, scheduler, epoch, cfg):
    loss_meter = AverageMeter()
    cm = ConfusionMatrix(num_classes=cfg.num_classes)
    npoints = cfg.num_points

    model.train()  # set model to training mode
    pbar = tqdm(enumerate(train_loader), total=train_loader.__len__())
    num_iter = 0
    for idx, data in pbar:
        for key in data.keys():
            data[key] = data[key].cuda(non_blocking=True)
        num_iter += 1
        points = data['x']
        target = data['y']
        """ bebug
        from openpoints.dataset import vis_points
        vis_points(data['pos'].cpu().numpy()[0])
        """
        points = _prepare_points(points, npoints)

        model_module = _model_module(model)
        consistency_cfg = cfg.get('consistency', None)
        corrupt_cfg = cfg.get('corrupt_aug', None)

        purifier_align_cfg = cfg.get('purifier_alignment', None)

        if consistency_cfg is not None and consistency_cfg.get('enabled', False):
            clean_data = _refresh_input_features(points, cfg)
            clean_logits = model(clean_data)
            clean_loss = model_module.get_loss(clean_logits, target)

            consistency_corrupt_cfg = _resolve_corrupt_cfg(consistency_cfg.get('corrupt_aug', corrupt_cfg), cfg, epoch)
            corrupt_points = _corrupt_points(points, consistency_corrupt_cfg, cfg)
            corrupt_data = _refresh_input_features(corrupt_points, cfg)
            corrupt_logits = model(corrupt_data)
            corrupt_loss = model_module.get_loss(corrupt_logits, target)
            kl_loss = _kl_consistency_loss(
                corrupt_logits,
                clean_logits,
                temperature=consistency_cfg.get('temperature', 1.0)
            )

            loss = clean_loss \
                + float(consistency_cfg.get('corrupt_weight', 1.0)) * corrupt_loss \
                + float(consistency_cfg.get('kl_weight', 0.5)) * kl_loss
            logits = clean_logits
        elif purifier_align_cfg is not None and purifier_align_cfg.get('enabled', False):
            clean_data = _refresh_input_features(points, cfg)
            clean_logits, clean_stage_feature = _forward_logits_and_stage_feature(
                model,
                clean_data,
                stage_index=int(purifier_align_cfg.get('stage', 0)),
            )
            clean_loss = model_module.get_loss(clean_logits, target)

            align_corrupt_cfg = _resolve_corrupt_cfg(
                purifier_align_cfg.get('corrupt_aug', corrupt_cfg),
                cfg,
                epoch,
            )
            corrupt_points = _corrupt_points(points, align_corrupt_cfg, cfg)
            corrupt_data = _refresh_input_features(corrupt_points, cfg)
            corrupt_logits, corrupt_stage_feature = _forward_logits_and_stage_feature(
                model,
                corrupt_data,
                stage_index=int(purifier_align_cfg.get('stage', 0)),
            )
            corrupt_loss = model_module.get_loss(corrupt_logits, target)
            align_loss = _feature_alignment_loss(
                clean_stage_feature,
                corrupt_stage_feature,
                mode=purifier_align_cfg.get('loss', 'cosine'),
            )

            loss = clean_loss + float(purifier_align_cfg.get('corrupt_weight', 0.0)) * corrupt_loss
            if align_loss is not None:
                loss = loss + float(purifier_align_cfg.get('align_weight', 0.2)) * align_loss
            logits = clean_logits
        else:
            train_points = _corrupt_points(points, _resolve_corrupt_cfg(corrupt_cfg, cfg, epoch), cfg)
            data = _refresh_input_features(train_points, cfg)
            logits, loss = model.get_logits_loss(data, target) if not hasattr(model, 'module') else model.module.get_logits_loss(data, target)
        loss.backward()

        # optimize
        if num_iter == cfg.step_per_update:
            if cfg.get('grad_norm_clip') is not None and cfg.grad_norm_clip > 0.:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), cfg.grad_norm_clip, norm_type=2)
            num_iter = 0
            optimizer.step()
            model.zero_grad()
            if not cfg.sched_on_epoch:
                scheduler.step(epoch)

        # update confusion matrix
        cm.update(logits.argmax(dim=1), target)
        loss_meter.update(loss.item())
        if idx % cfg.print_freq == 0:
            pbar.set_description(f"Train Epoch [{epoch}/{cfg.epochs}] "
                                 f"Loss {loss_meter.val:.3f} Acc {cm.overall_accuray:.2f}")
    macc, overallacc, accs = cm.all_acc()
    return loss_meter.avg, macc, overallacc, accs, cm


@torch.no_grad()
def validate(model, val_loader, cfg):
    model.eval()  # set model to eval mode
    cm = ConfusionMatrix(num_classes=cfg.num_classes)
    npoints = cfg.num_points
    pbar = tqdm(enumerate(val_loader), total=val_loader.__len__())
    for idx, data in pbar:
        for key in data.keys():
            data[key] = data[key].cuda(non_blocking=True)
        target = data['y']
        points = _prepare_points(data['x'], npoints, resample_if_needed=False)
        logits = model(_build_model_input(points, cfg))
        cm.update(logits.argmax(dim=1), target)

    tp, count = cm.tp, cm.count
    if cfg.distributed:
        dist.all_reduce(tp), dist.all_reduce(count)
    macc, overallacc, accs = cm.cal_acc(tp, count)
    return macc, overallacc, accs, cm
