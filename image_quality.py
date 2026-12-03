import os
import random
import numpy as np
import torch
from tqdm import tqdm

import lpips
from torchmetrics.functional import structural_similarity_index_measure as ssim_fn

from utils import *
import cfgs as c
from model.DINN import WM_INN

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
try:
    torch.use_deterministic_algorithms(True, warn_only=True)
except Exception as e:
    print(f'use_deterministic_algorithms unavailable, skipped: {e}')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

lpips_loss = lpips.LPIPS(verbose=False).to(device)
lpips_loss.eval()

# ORIG_DIR   = 'wm_image/valid_originals'
# STEGO1_DIR = 'wm_image/valid_stegos_1'
# STEGO2_DIR = 'wm_image/valid_stegos_2'
# for d in (ORIG_DIR, STEGO1_DIR, STEGO2_DIR):
#     os.makedirs(d, exist_ok=True)

wm_model = WM_INN(c.cropsize, c.message_length).to(device)
if c.train_continue:
    net_state, _, _ = load_checkpoint(c.MODEL_PATH + 'weights/' + c.suffix)
    if net_state is not None:
        wm_model.load_state_dict(net_state)
wm_model.eval()

_, validloader = get_data_loaders(
    c.TRAIN_PATH, c.VAL_PATH,
    c.batch_size_train, c.batchsize_valid,
    c.cropsize,
)


def gen_random_msg64(bs):
    bits = np.random.choice([0, 1], (bs, 64)).astype(np.float32)
    return torch.from_numpy((bits * 2 - 1) * 0.5).to(device)


def to_uint8_img(t):
    t = t.detach().float().cpu()
    if t.min() < 0:
        t = (t + 1.0) / 2.0
    t = t.clamp(0, 1)
    return (t * 255.0).round().byte().permute(1, 2, 0).numpy()


def psnr_uint8(a, b, max_val=255.0):
    d = a.astype(np.float64) - b.astype(np.float64)
    mse = float((d * d).mean())
    if mse == 0.0:
        return float('inf')
    return 10.0 * np.log10(max_val ** 2 / mse)


def prep_lpips(x):
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)
    if x.min() >= 0:
        x = x * 2 - 1
    return x


def compute_ssim(x, y):
    vals = []
    for i in range(x.shape[0]):
        v = ssim_fn(x[i:i + 1], y[i:i + 1], data_range=2.0).item()
        vals.append(v)
    return np.array(vals, dtype=np.float64)


def compute_lpips(lpips_fn, x, y):
    with torch.no_grad():
        d = lpips_fn(prep_lpips(x), prep_lpips(y))
        d = d.view(-1)
        return d.detach().cpu().numpy().astype(np.float64)


def summarize_psnr(name, arr):
    a = np.asarray(arr, dtype=np.float64)
    fin = a[np.isfinite(a)]
    mean = float(fin.mean()) if len(fin) else float('inf')
    print(f"[{name}] mean: {mean:.6f} dB")


def summarize_metric(name, arr):
    a = np.asarray(arr, dtype=np.float64)
    fin = a[np.isfinite(a)]
    mean = float(fin.mean()) if len(fin) else float('nan')
    print(f"[{name}] mean: {mean:.6f}")


if __name__ == '__main__':
    idx = 0
    psnr_1_list, psnr_t_list = [], []
    ssim_1_list, ssim_t_list = [], []
    lpips_1_list, lpips_t_list = [], []

    with torch.no_grad():
        for cover_img, _ in tqdm(validloader, desc='Embedding x2', ncols=100):
            cover_img = cover_img.to(device)
            bs = cover_img.shape[0]

            msg1 = gen_random_msg64(bs)
            msg2 = gen_random_msg64(bs)

            stego1, _ = wm_model([cover_img, msg1])
            stego2, _ = wm_model([stego1, msg2])

            lp_1 = compute_lpips(lpips_loss, stego1.detach(), cover_img)
            lp_t = compute_lpips(lpips_loss, stego2.detach(), cover_img)

            ss_1 = compute_ssim(stego1.detach(), cover_img)
            ss_t = compute_ssim(stego2.detach(), cover_img)

            for i in range(bs):
                name = f'{idx:06d}.png'
                o  = to_uint8_img(cover_img[i])
                s1 = to_uint8_img(stego1[i])
                s2 = to_uint8_img(stego2[i])

                # Image.fromarray(s1).save(os.path.join(STEGO1_DIR, name))
                # Image.fromarray(s2).save(os.path.join(STEGO2_DIR, name))

                psnr_1_list.append(psnr_uint8(o, s1))
                psnr_t_list.append(psnr_uint8(o, s2))

                ssim_1_list.append(float(ss_1[i]))
                ssim_t_list.append(float(ss_t[i]))

                lpips_1_list.append(float(lp_1[i]))
                lpips_t_list.append(float(lp_t[i]))

                idx += 1

    print(f"\nDone: {idx} images.")
    print("=" * 70)

    print("\n========== PSNR ==========")
    summarize_psnr('Original vs Stego1', psnr_1_list)
    print("-" * 70)
    summarize_psnr('Original vs Stego2', psnr_t_list)

    print("\n========== SSIM ==========")
    summarize_metric('Original vs Stego1', ssim_1_list)
    summarize_metric('Original vs Stego2', ssim_t_list)

    print("\n========== LPIPS ==========")
    summarize_metric('Original vs Stego1', lpips_1_list)
    summarize_metric('Original vs Stego2', lpips_t_list)

    print("=" * 70)