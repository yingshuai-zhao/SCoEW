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

results_by_embed = defaultdict(lambda: defaultdict(list))


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def record(embed_count, noise_name, value):
    if torch.is_tensor(value):
        value = value.detach().cpu().item()
    results_by_embed[embed_count][noise_name].append(float(value))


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


def run_experiment(noise_name, noiser, embed_count):
    desc = f'{noise_name} | {embed_count} emb'
    with torch.no_grad():
        for cover_img, _ in tqdm(validloader, desc=desc, ncols=100, leave=False):
            cover_img = cover_img.to(device)
            bs = cover_img.shape[0]

            msgs = [gen_random_msg(bs) for _ in range(embed_count)]

            for msg in msgs:
                stego, _ = wm_model([cover_img, msg])
                cover_img = stego
                stego = noiser([stego, cover_img])[0]

            g_zero = torch.zeros(bs, c.message_length, device=device)
            _, p_zero = wm_model([stego, g_zero], rev=True)

            acc_val = acc(msgs[0], p_zero)
            record(embed_count, noise_name, acc_val)

            del cover_img, msgs, stego, g_zero, p_zero
    cleanup()


if __name__ == '__main__':
    EMBED_COUNTS = [2, 3, 4, 5]
    noise_layers = build_noise_layers()
    noise_names = list(noise_layers.keys())

    print("=" * 80)
    print(f"Plan: {len(noise_layers)} noise layers x {len(EMBED_COUNTS)} embed counts")
    print(f"  Noise layers : {noise_names}")
    print(f"  Embed counts : {EMBED_COUNTS}")
    print(f"  Metric       : null-key extraction accuracy of msg1")
    print("=" * 80)

    for noise_name, noiser in noise_layers.items():
        for embed_count in EMBED_COUNTS:
            run_experiment(noise_name, noiser, embed_count)

    lines = []

    header = f"{'EmbCount':>10s} | " + \
             " | ".join([f"{n:>15s}" for n in noise_names]) + \
             f" | {'AVG':>15s}"
    sep = "=" * len(header)
    lines.append(sep)
    lines.append("Table 1: null-key extraction accuracy of msg1 per (embed count, noise)")
    lines.append(sep)
    lines.append(header)
    lines.append("-" * len(header))

    for ec in EMBED_COUNTS:
        row_vals = []
        for n in noise_names:
            vals = np.array(results_by_embed[ec][n], dtype=np.float64)
            row_vals.append(vals.mean() if len(vals) > 0 else float('nan'))
        avg = np.nanmean(row_vals) if any(not np.isnan(v) for v in row_vals) else float('nan')
        line = f"{ec:>10d} | " + \
               " | ".join([f"{v:>15.4f}" for v in row_vals]) + \
               f" | {avg:>15.4f}"
        lines.append(line)
    lines.append(sep)

    lines.append("")
    lines.append("=" * 50)
    lines.append("Table 2: summary averaged over all noise layers")
    lines.append("=" * 50)
    lines.append(f"{'Embed Times':>15s} | {'Avg Extraction Acc (msg1)':>26s}")
    lines.append("-" * 50)
    for ec in EMBED_COUNTS:
        all_vals = []
        for n in noise_names:
            all_vals.extend(results_by_embed[ec][n])
        avg = np.mean(all_vals) if len(all_vals) > 0 else float('nan')
        std = np.std(all_vals) if len(all_vals) > 0 else float('nan')
        lines.append(f"{ec:>15d} | {avg:>16.4f} +/- {std:.4f}")
    lines.append("=" * 50)

    print("\n" + "\n".join(lines) + "\n")