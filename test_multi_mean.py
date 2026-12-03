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


def gen_random_msg(bs):
    return torch.Tensor(np.random.choice([-0.5, 0.5], (bs, c.message_length))).to(device)


def gen_g(msg):
    return g_enc(msg)


def acc(msg, pred):
    v = decoded_message_error_rate_batch(msg, pred)
    if torch.is_tensor(v):
        v = v.detach().cpu().item()
    return 1.0 - float(v)


noisers = [
    ('Identity',       Identity()),
    ('Gaussian_Noise', Gaussian_Noise(0, 1)),
    ('GaussianBlur',   GaussianBlur()),
    ('Dropout',        Dropout([0.3, 0.3])),
    ('Resize',         Resize([0.5, 0.5])),
    ('JpegTest',       JpegTest(50)),
]

EMBED_COUNTS = [3, 4, 5]
MAX_MSG = max(EMBED_COUNTS)

table = defaultdict(lambda: defaultdict(list))


def print_table(t, title):
    print(f"\n{title}")
    print("\t".join(["Embeddings"] + [f"Msg{i}" for i in range(1, MAX_MSG + 1)]))
    for n in EMBED_COUNTS:
        row = [str(n)]
        for i in range(1, MAX_MSG + 1):
            if i <= n:
                vals = np.array(t[n][i], dtype=np.float64)
                row.append(f"{vals.mean():.4f}" if len(vals) > 0 else "-")
            else:
                row.append("-")
        print("\t".join(row))


if __name__ == '__main__':
    with torch.no_grad():
        for noiser_name, noiser in noisers:
            for cover_img, _ in tqdm(validloader, desc=noiser_name, ncols=100):
                cover_img = cover_img.to(device)
                bs = cover_img.shape[0]

                for n in EMBED_COUNTS:
                    stego = cover_img
                    msgs, gs = [], []
                    for _ in range(n):
                        msg = gen_random_msg(bs)
                        g = gen_g(msg)
                        out, _ = wm_model([stego, msg])
                        stego = noiser([out, cover_img])[0]
                        msgs.append(msg)
                        gs.append(g)
                    for i in range(n):
                        _, pred = wm_model([stego, gs[i]], rev=True)
                        table[n][i + 1].append(acc(msgs[i], pred))
                    del stego, msgs, gs
                del cover_img
            cleanup()

    print_table(table, "3/4/5 averaged")