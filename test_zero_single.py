import gc
import random
import numpy as np
from collections import defaultdict
import torch
from tqdm import tqdm

from utils import *
import cfgs as c
from model.DINN import WM_INN
from model.guidance_encoder import G_Encoder
from typical_noise_layers.jpeg import JpegTest
from typical_noise_layers.identity import Identity
from typical_noise_layers.Gaussian_noise import Gaussian_Noise
from typical_noise_layers.gaussian_blur import GaussianBlur
from typical_noise_layers.dropout import Dropout
from typical_noise_layers.resize import Resize

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

results = defaultdict(list)


def record(noise_name, value):
    if torch.is_tensor(value):
        value = value.detach().cpu().item()
    results[noise_name].append(float(value))


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


wm_model = WM_INN(c.cropsize, c.message_length).to(device)
g_enc = G_Encoder(msg_length=c.message_length).to(device)

if c.train_continue:
    net_state, g_enc_state, _ = load_checkpoint(c.MODEL_PATH + 'weights/' + c.suffix)
    if net_state is not None:
        wm_model.load_state_dict(net_state)
    if g_enc_state is not None:
        g_enc.load_state_dict(g_enc_state)

wm_model.eval()
g_enc.eval()

_, validloader = get_data_loaders(
    c.TRAIN_PATH, c.VAL_PATH,
    c.batch_size_train, c.batchsize_valid, c.cropsize,
)


def build_noise_layers():
    return {
        'Identity':       Identity(),
        'Gaussian_Noise': Gaussian_Noise(0, 1),
        'GaussianBlur':   GaussianBlur(),
        'Dropout':        Dropout([0.3, 0.3]),
        'Resize':         Resize([0.5, 0.5]),
        'Jpeg50':         JpegTest(50),
    }


def gen_random_msg(bs):
    return torch.Tensor(np.random.choice([-0.5, 0.5], (bs, c.message_length))).to(device)


def gen_g(msg):
    return g_enc(msg)


def acc(msg, pred):
    v = decoded_message_error_rate_batch(msg, pred)
    if torch.is_tensor(v):
        v = v.detach().cpu().item()
    return 1.0 - float(v)


def run_experiment(noise_name, test_noiser):
    with torch.no_grad():
        for cover_img, _ in tqdm(validloader, desc=noise_name, ncols=100):
            cover_img = cover_img.to(device)
            bs = cover_img.shape[0]

            msg1 = gen_random_msg(bs)
            g1 = gen_g(msg1)

            stego1, _ = wm_model([cover_img, msg1])
            stego1 = test_noiser([stego1, cover_img])[0]

            g_zero = torch.zeros_like(g1)
            _, p_zero = wm_model([stego1, g_zero], rev=True)

            record(noise_name, acc(msg1, p_zero))

            del cover_img, msg1, g1
            del stego1, g_zero, p_zero
    cleanup()


if __name__ == '__main__':
    noise_layers = build_noise_layers()
    print(f"Testing {len(noise_layers)} noise layers: {list(noise_layers.keys())}")

    for noise_name, test_noiser in noise_layers.items():
        run_experiment(noise_name, test_noiser)

    lines = []
    lines.append("=" * 60)
    lines.append("Single embed + null-key extraction accuracy vs msg1 (expected ~0.5)")
    lines.append("=" * 60)
    lines.append(f"{'Noise':<20s} | {'Mean Acc':>10s} | {'Std':>10s} | {'N':>6s}")
    lines.append("-" * 60)

    for noise_name in noise_layers.keys():
        vals = np.array(results.get(noise_name, []), dtype=np.float64)
        mean = vals.mean() if len(vals) > 0 else float('nan')
        std = vals.std() if len(vals) > 0 else float('nan')
        lines.append(f"{noise_name:<20s} | {mean:>10.4f} | {std:>10.4f} | {len(vals):>6d}")

    all_vals = []
    for noise_name in noise_layers.keys():
        all_vals.extend(results.get(noise_name, []))
    if all_vals:
        arr = np.array(all_vals, dtype=np.float64)
        lines.append("-" * 60)
        lines.append(f"{'OVERALL (avg of noises)':<20s} | "
                     f"{arr.mean():>10.4f} | {arr.std():>10.4f} | {len(arr):>6d}")
    lines.append("=" * 60)

    print("\n" + "\n".join(lines) + "\n")