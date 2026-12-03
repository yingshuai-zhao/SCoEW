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
from typical_noise_layers.gaussian_blur import GaussianBlur
from typical_noise_layers.Gaussian_noise import Gaussian_Noise
from typical_noise_layers.dropout import Dropout
from typical_noise_layers.resize import Resize
from typical_noise_layers.identity import Identity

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

results = defaultdict(lambda: defaultdict(list))


def record(exp_name, metric_name, value):
    if torch.is_tensor(value):
        value = value.detach().cpu().item()
    results[exp_name][metric_name].append(float(value))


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

trainloader, validloader = get_data_loaders(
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


def apply_noise(layer, stego, cover):
    return layer([stego.clone(), cover.clone()])[0]


TPR_I = 12
TPR_I_SCAN = list(range(TPR_I, 24))
FP_THRESHOLD = 12

tpr_counts = defaultdict(lambda: {'hit': 0, 'total': 0})
fp_counts = defaultdict(int)


def record_tpr(exp_name, tag, msg, pred):
    msg_bits = (msg > 0).long()
    pred_bits = (pred > 0).long()
    err = (msg_bits != pred_bits).sum(dim=1)
    total = err.numel()
    for i in TPR_I_SCAN:
        key = f'{exp_name} / {tag} @i={i}'
        tpr_counts[key]['hit'] += int((err <= i).sum().item())
        tpr_counts[key]['total'] += total


def record_fp(exp_name, tag, msg, pred):
    msg_bits = (msg > 0).long()
    pred_bits = (pred > 0).long()
    err = (msg_bits != pred_bits).sum(dim=1)
    fp_counts[f'{exp_name} / {tag}'] += int((err <= FP_THRESHOLD).sum().item())


def gen_random_msg(bs):
    wm_bits = np.random.choice([0, 1], (bs, 64)).astype(np.int64)
    return torch.Tensor((wm_bits.astype(np.float32) * 2 - 1) * 0.5).to(device)


def gen_g(msg):
    return g_enc(msg)


def acc_64bit(msg, pred):
    msg_bits = (msg > 0).long()
    pred_bits = (pred > 0).long()
    return float((msg_bits == pred_bits).float().mean().item())


def run_experiment(exp_name, noise_layer):
    with torch.no_grad():
        for cover_img, _ in tqdm(validloader, desc=exp_name, ncols=100):
            cover_img = cover_img.to(device)
            bs = cover_img.shape[0]

            msg1 = gen_random_msg(bs)
            msg2 = gen_random_msg(bs)
            g1 = gen_g(msg1)
            g2 = gen_g(msg2)

            stego1, _ = wm_model([cover_img, msg1])

            stego1 = apply_noise(noise_layer, stego1, cover_img)
            stego2, _ = wm_model([stego1, msg2])

            stego2 = apply_noise(noise_layer, stego2, cover_img)

            _, p_g1 = wm_model([stego2, g1], rev=True)
            _, p_g2 = wm_model([stego2, g2], rev=True)

            record(exp_name, 'g1_extract_msg1', acc_64bit(msg1, p_g1))
            record(exp_name, 'g2_extract_msg2', acc_64bit(msg2, p_g2))
            record(exp_name, 'g1_against_msg2', acc_64bit(msg2, p_g1))
            record(exp_name, 'g2_against_msg1', acc_64bit(msg1, p_g2))

            record_tpr(exp_name, 'g1_extract_msg1', msg1, p_g1)
            record_tpr(exp_name, 'g2_extract_msg2', msg2, p_g2)

            record_fp(exp_name, 'g1_against_msg2', msg2, p_g1)
            record_fp(exp_name, 'g2_against_msg1', msg1, p_g2)

            del cover_img, msg1, msg2, g1, g2
            del stego1, stego2, p_g1, p_g2
    cleanup()


EXP_PREFIX = 'Exp2_two_embeds_'


def _get_distortions():
    return sorted(
        exp_name[len(EXP_PREFIX):]
        for exp_name in results.keys()
        if exp_name.startswith(EXP_PREFIX)
    )


def _mean_std(vals):
    vals = np.asarray(vals, dtype=np.float64)
    if vals.size == 0:
        return float('nan'), float('nan')
    return float(vals.mean()), float(vals.std())


def _tpr(exp_name, tag):
    cnt = tpr_counts.get(f'{exp_name} / {tag} @i={TPR_I}')
    if not cnt or cnt['total'] == 0:
        return float('nan'), 0
    return cnt['hit'] / cnt['total'], cnt['total']


def _fp(exp_name):
    a = fp_counts.get(f'{exp_name} / g1_against_msg2', 0)
    b = fp_counts.get(f'{exp_name} / g2_against_msg1', 0)
    return a, b, a + b


def print_final_table():
    distortions = _get_distortions()
    header = (f"  {'Distortion':<16s} | {'ACC(g1)':>17s} | {'ACC(g2)':>17s} | "
              f"{'Avg ACC':>8s} | {'FP(g1|msg2)':>11s} | {'FP(g2|msg1)':>11s} | "
              f"{'FP(total)':>9s} | {'N':>4s}")
    sep = "=" * len(header)
    print("\n" + sep)
    print(f"Final comparison (ACC mean +/- std; "
          f"FP = wrong-key samples with err <= {FP_THRESHOLD})")
    print(sep)
    print(header)
    print("  " + "-" * (len(header) - 2))
    if not distortions:
        print("  (no data)")
        print(sep + "\n")
        return
    for d in distortions:
        exp = f'{EXP_PREFIX}{d}'
        am, asd = _mean_std(results[exp].get('g1_extract_msg1', []))
        bm, bsd = _mean_std(results[exp].get('g2_extract_msg2', []))
        with np.errstate(invalid='ignore'):
            avg = float(np.nanmean([am, bm]))
        fa, fb, ftot = _fp(exp)
        n = len(results[exp].get('g1_extract_msg1', []))
        print(f"  {d:<16s} | {am:.4f}+/-{asd:.4f} | {bm:.4f}+/-{bsd:.4f} | "
              f"{avg:.4f} | {fa:>11d} | {fb:>11d} | {ftot:>9d} | {n:>4d}")
    print(sep + "\n")


def print_tpr_table():
    distortions = _get_distortions()
    header = (f"  {'Distortion':<16s} | {'TPR(g1)':>10s} | {'TPR(g2)':>10s} | "
              f"{'Avg TPR':>10s} | {'N':>6s}")
    sep = "=" * len(header)
    print(sep)
    print(f"TPR table (threshold: err <= {TPR_I}, ACC >= {(64 - TPR_I) / 64:.4f})")
    print(sep)
    print(header)
    print("  " + "-" * (len(header) - 2))
    if not distortions:
        print("  (no data)")
        print(sep + "\n")
        return
    for d in distortions:
        exp = f'{EXP_PREFIX}{d}'
        tpr_a, n_a = _tpr(exp, 'g1_extract_msg1')
        tpr_b, n_b = _tpr(exp, 'g2_extract_msg2')
        with np.errstate(invalid='ignore'):
            avg = float(np.nanmean([tpr_a, tpr_b]))
        n = max(n_a, n_b)
        print(f"  {d:<16s} | {tpr_a:>10.4f} | {tpr_b:>10.4f} | "
              f"{avg:>10.4f} | {n:>6d}")
    print(sep + "\n")


if __name__ == '__main__':
    noise_layers = build_noise_layers()
    print(f"Testing {len(noise_layers)} noise layers: {list(noise_layers.keys())}")
    print(f"TPR threshold: err <= {TPR_I} (ACC >= {(64 - TPR_I) / 64:.4f})")
    print(f"FP threshold: err <= {FP_THRESHOLD}")

    for noise_name, layer in noise_layers.items():
        exp_name = f'{EXP_PREFIX}{noise_name}'
        print(f"\nRunning: {exp_name}")
        run_experiment(exp_name, layer)

    print_final_table()
    print_tpr_table()