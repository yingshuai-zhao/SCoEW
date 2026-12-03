import os
import logging
from datetime import datetime
import torch
import numpy as np
from torchvision import datasets, transforms
import torch.nn.functional as F
import torchvision
from torch.nn.functional import mse_loss as mse


class AverageMeter(object):
    """Computes and stores the current value, sum, count, and average."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        if val != np.nan and val != np.inf:
            self.val = val
            self.sum += val * n
            self.count += n
            self.avg = self.sum / self.count


def get_data_loaders(train_folder, valid_folder, train_batchsize, valid_batchsize, cropsize=128):
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomCrop([cropsize, cropsize], pad_if_needed=True),
            torchvision.transforms.RandomHorizontalFlip(),
            torchvision.transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ]),
        'valid': transforms.Compose([
            transforms.Resize((cropsize, cropsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ]),
        'test': transforms.Compose([
            transforms.Resize([cropsize, cropsize]),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
    }

    train_images = datasets.ImageFolder(train_folder, data_transforms['train'])
    train_loader = torch.utils.data.DataLoader(train_images, batch_size=train_batchsize,
                                                shuffle=True, pin_memory=True, num_workers=8, drop_last=True)

    valid_images = datasets.ImageFolder(valid_folder, data_transforms['valid'])
    valid_loader = torch.utils.data.DataLoader(valid_images, batch_size=valid_batchsize,
                                                shuffle=False, pin_memory=True, num_workers=8, drop_last=True)

    print('Data loaded.')
    return train_loader, valid_loader


def get_data_loaders_test(test_folder, test_batchsize, cropsize=128):
    data_transforms = transforms.Compose([
        transforms.Resize([cropsize, cropsize]),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    test_images = datasets.ImageFolder(test_folder, data_transforms)
    test_loader = torch.utils.data.DataLoader(test_images, batch_size=test_batchsize,
                                                shuffle=False, pin_memory=True, num_workers=8, drop_last=True)

    print('Data loaded.')
    return test_loader


def save_valid_images(imgs, imgs_w, imgs_w2, imgs_num, epoch, folder, resize_to=None):
    images = imgs[:imgs_num, :, :, :].cpu()
    imgs_w = imgs_w[:imgs_num, :, :, :].cpu()
    imgs_w2 = imgs_w2[:imgs_num, :, :, :].cpu()

    # scale values to range [0, 1] from original range of [-1, 1]
    images = (images + 1) / 2
    imgs_w = (imgs_w + 1) / 2
    imgs_w2 = (imgs_w2 + 1) / 2

    if resize_to is not None:
        images = F.interpolate(images, size=resize_to)
        imgs_w = F.interpolate(imgs_w, size=resize_to)
        imgs_w2 = F.interpolate(imgs_w2, size=resize_to)
    imgs_residual1 = images - imgs_w
    imgs_residual2 = images - imgs_w2

    stacked_images = torch.cat([images, imgs_w, imgs_w2, imgs_residual1*3, imgs_residual2*3], dim=0)
    filename = os.path.join(folder, 'epoch-{}.png'.format(epoch))
    torchvision.utils.save_image(stacked_images, filename, normalize=False, nrow=imgs_num, padding=3, pad_value=1)


def save_images(imgs, folder, num=1, name='results', resize_to=None):
    # scale values to range [0, 1] from original range of [-1, 1]
    imgs = (imgs + 1) / 2

    if resize_to is not None:
        imgs = F.interpolate(imgs, size=resize_to)
    for i in range(num, num+imgs.shape[0]):
        filename = os.path.join(folder, name+'-{}.jpg'.format(i))
        torchvision.utils.save_image(imgs[i-num], filename, normalize=False)
    return num+imgs.shape[0]


def load_checkpoint(filepath, load_net=True, load_g_enc=True, load_opt=True):
    checkpoint = torch.load(filepath, map_location='cpu')
    net_state = checkpoint.get('net', None)
    g_enc_state = checkpoint.get('g_enc', None)
    opt_state = checkpoint.get('opt', None)

    if net_state is not None:
        net_state = {k: v for k, v in net_state.items() if 'tmp_var' not in k}

    return net_state, g_enc_state, opt_state


def clamp(input, min=None, max=None):
    ndim = input.ndimension()
    if min is None:
        pass
    elif isinstance(min, (float, int)):
        input = torch.clamp(input, min=min)
    elif isinstance(min, torch.Tensor):
        if min.ndimension() == ndim - 1 and min.shape == input.shape[1:]:
            input = torch.max(input, min.view(1, *min.shape))
        else:
            assert min.shape == input.shape
            input = torch.max(input, min)
    else:
        raise ValueError("min can only be None | float | torch.Tensor")

    if max is None:
        pass
    elif isinstance(max, (float, int)):
        input = torch.clamp(input, max=max)
    elif isinstance(max, torch.Tensor):
        if max.ndimension() == ndim - 1 and max.shape == input.shape[1:]:
            input = torch.min(input, max.view(1, *max.shape))
        else:
            assert max.shape == input.shape
            input = torch.min(input, max)
    else:
        raise ValueError("max can only be None | float | torch.Tensor")
    return input


def decoded_message_error_rate(message, decoded_message):
    message = message.view(message.shape[0], -1).squeeze()
    length = message.shape[0]
    message = message.gt(0)
    decoded_message = decoded_message.gt(0)
    error_rate = float(sum(message != decoded_message)) / length
    return error_rate


def decoded_message_error_rate_batch(messages, decoded_messages):
    error_rate = 0.0
    batch_size = len(messages)
    for i in range(batch_size):
        error_rate += decoded_message_error_rate(messages[i], decoded_messages[i])
    error_rate /= batch_size
    return error_rate


def setup_logger(logger_name, root, phase, level=logging.INFO, screen=False, tofile=False):
    lg = logging.getLogger(logger_name)
    formatter = logging.Formatter('%(asctime)s.%(msecs)03d - %(levelname)s: %(message)s',
                                  datefmt='%y-%m-%d %H:%M:%S')
    lg.setLevel(level)
    if tofile:
        log_file = os.path.join(root, phase + '_{}.log'.format(datetime.now().strftime('%y%m%d-%H%M%S')))
        fh = logging.FileHandler(log_file, mode='w')
        fh.setFormatter(formatter)
        lg.addHandler(fh)
    if screen:
        sh = logging.StreamHandler()
        sh.setFormatter(formatter)
        lg.addHandler(sh)


def psnr(input: torch.Tensor, target: torch.Tensor, max_val: float) -> torch.Tensor:
    input = clamp(((input.detach().cpu().squeeze()/2)+0.5) * max_val, 0, max_val)
    target = clamp(((target.detach().cpu().squeeze()/2)+0.5) * max_val, 0, max_val)
    if not isinstance(input, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor but got {type(target)}.")

    if not isinstance(target, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor but got {type(input)}.")

    if input.shape != target.shape:
        raise TypeError(f"Expected tensors of equal shapes, but got {input.shape} and {target.shape}")

    return 10.0 * torch.log10(max_val ** 2 / mse(input, target, reduction='mean'))


def info_nce_loss(anchor, pos_sample, neg_samples, temperature=0.2):
    anchor_norm = F.normalize(anchor, dim=-1, eps=1e-8)
    pos_norm = F.normalize(pos_sample, dim=-1, eps=1e-8)
    pos_sim = (anchor_norm * pos_norm).sum(dim=-1) / temperature

    neg_sim_list = []
    for neg in neg_samples:
        neg_norm = F.normalize(neg, dim=-1, eps=1e-8)
        sim = (anchor_norm * neg_norm).sum(dim=-1) / temperature
        neg_sim_list.append(sim)
    neg_sim = torch.stack(neg_sim_list, dim=-1)

    logits = torch.cat([pos_sim.unsqueeze(-1), neg_sim], dim=-1)
    labels = torch.zeros(logits.shape[0], dtype=torch.long, device=anchor.device)

    reg_loss = (neg_sim ** 2).mean()

    return F.cross_entropy(logits, labels) + reg_loss


def info_nce_loss_new(
    anchor,
    pos_sample,
    neg_samples,
    temperature=0.2,
    reg_weight=1.0,
    beta=1.0,
    margin=0.125,
    alpha=5.0,
    eps=1e-2,
    hard=True
):
    anchor = anchor.float()
    pos_sample = pos_sample.float()

    anchor_norm = F.normalize(anchor, dim=-1, eps=eps)
    anchor_sign = anchor.sign()

    pos_norm = F.normalize(pos_sample, dim=-1, eps=eps)
    pos_cos = (anchor_norm * pos_norm).sum(dim=-1)

    if len(neg_samples) == 0:
        return (1.0 - pos_cos).mean()

    neg_energy_list = []

    for neg in neg_samples:
        neg = neg.float()

        neg_norm = F.normalize(neg, dim=-1, eps=eps)
        neg_cos = (anchor_norm * neg_norm).sum(dim=-1)

        neg_soft = torch.tanh(alpha * neg)

        if hard:
            neg_sign = torch.where(
                neg >= 0,
                torch.ones_like(neg),
                -torch.ones_like(neg)
            )
            neg_bit = neg_soft + (neg_sign - neg_soft).detach()
        else:
            neg_bit = neg_soft

        bit_cos = (anchor_sign * neg_bit).mean(dim=-1)

        bit_penalty = F.relu(bit_cos.abs() - margin).square()

        neg_energy = neg_cos.square() + beta * bit_penalty
        neg_energy_list.append(neg_energy)

    neg_energy = torch.stack(neg_energy_list, dim=-1)

    pos_logits = pos_cos / temperature
    neg_logits = neg_energy / temperature

    logits = torch.cat([pos_logits.unsqueeze(-1), neg_logits], dim=-1)

    labels = torch.zeros(logits.shape[0], dtype=torch.long, device=anchor.device)

    loss_cl = F.cross_entropy(logits, labels)
    reg_loss = neg_energy.mean()

    return loss_cl + reg_weight * reg_loss


def info_nce_loss_bit(anchor, pos_sample, neg_samples, temperature=0.2):
    def bit_similarity(a, b):
        a = torch.tanh(a)
        b = torch.tanh(b)
        return ((a * b) + 1).mean(dim=-1)

    pos_sim = bit_similarity(anchor, pos_sample) / temperature

    neg_sim_list = []
    for neg in neg_samples:
        sim = bit_similarity(anchor, neg) / temperature
        neg_sim_list.append(sim)

    neg_sim = torch.stack(neg_sim_list, dim=-1)

    logits = torch.cat([pos_sim.unsqueeze(-1), neg_sim], dim=-1)
    labels = torch.zeros(logits.shape[0], dtype=torch.long, device=anchor.device)

    return F.cross_entropy(logits, labels)


def bit_independence_loss(pred, msg, eps=1e-3, min_std=0.25):
    p = torch.tanh(pred)
    p_c = p - p.mean(dim=0, keepdim=True)
    m_c = msg - msg.mean(dim=0, keepdim=True)
    p_n = p_c / (p_c.std(dim=0, keepdim=True) + eps)
    m_n = m_c / (m_c.std(dim=0, keepdim=True) + eps)
    bit_corr = (p_n * m_n).mean(dim=0)
    loss_corr = (bit_corr ** 2).mean()

    std_per_bit = p.std(dim=0)
    loss_std = F.relu(min_std - std_per_bit).pow(2).mean()
    return loss_corr + loss_std


def bit_marginal_balance_loss(pred, alpha=5.0, eps=1e-6):
    p = torch.sigmoid(alpha * pred)
    p_mean = p.mean(dim=0)
    return ((p_mean - 0.5) ** 2).mean()