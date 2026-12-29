"""Use the historical EEGNet temporal/spatial blocks, with trial pooling and a masked reconstruction head."""

import sys

import numpy as np
import torch
from audit import DATA
from torch import nn

sys.path.insert(0, str(DATA / "results/round3"))
from eegnet import EEGNet

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        net = EEGNet(6, samples=200)
        self.blocks = nn.Sequential(
            net.temporal,
            net.bn1,
            net.spatial,
            net.bn2,
            net.elu,
            net.pool1,
            nn.Dropout(0.5),
            net.depth,
            net.point,
            net.bn3,
            nn.ELU(),
            net.pool2,
            nn.Dropout(0.5),
        )

    def forward(self, x):
        return self.blocks(x[:, None]).flatten(1)


class Decoder(nn.Module):
    def __init__(self, seed, n_classes=3):
        super().__init__()
        torch.manual_seed(seed)
        self.encoder = Encoder()
        self.head = nn.Linear(16 * 6, n_classes)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (2, 6, 200):
            raise ValueError("Expected two six-channel scalp windows")
        latent = self.encoder(x.flatten(0, 1)).reshape(len(x), 2, -1)
        return self.head(latent.mean(1))


def rms(x):
    if not len(x):
        raise ValueError("Empty normalization set")
    return np.sqrt(np.mean(x.reshape(-1, 6, 200) ** 2, axis=(0, 2))).clip(min=1e-5)[None, :, None]


def noise_control(x, seed):
    # Independent phase rotations preserve every channel's Fourier magnitudes.
    power = np.fft.rfft(x, axis=-1)
    phase = np.random.default_rng(seed).uniform(-np.pi, np.pi, power.shape)
    phase[..., 0] = phase[..., -1] = 0
    return np.fft.irfft(power * np.exp(1j * phase), n=200, axis=-1).astype(np.float32)


def train_ssl(seed, real=None, syn=None, half=False):
    if real is None and syn is None:
        raise ValueError("Missing unlabeled windows")
    if real is not None:
        real = real.reshape(-1, 6, 200)
        real = torch.from_numpy(real / rms(real))
    if syn is not None:
        syn = torch.from_numpy(syn / rms(syn))
    net = Decoder(seed).encoder
    reconstruction = nn.Linear(96, 1200)
    opt = torch.optim.Adam([*net.parameters(), *reconstruction.parameters()], lr=0.001)
    rng = np.random.default_rng(seed + 301)

    def batches(n, size):
        draws = []
        while len(draws) < size:
            draws.extend(rng.permutation(n))
        return np.array(draws[:size]).reshape(24, -1)

    real_idx = (
        batches(len(real), 24 * (12 if half or syn is not None else 24))
        if real is not None
        else None
    )
    syn_idx = batches(len(syn), 24 * (12 if real is not None else 24)) if syn is not None else None
    losses = []
    for step in range(24):
        parts = []
        if real is not None:
            parts.append(real[real_idx[step]])
        if syn is not None:
            parts.append(syn[syn_idx[step]])
        x = torch.cat(parts)
        start = torch.from_numpy(rng.integers(0, 161, len(x)))
        mask = (torch.arange(200)[None, :] - start[:, None]).ge(0) & (
            torch.arange(200)[None, :] - start[:, None]
        ).lt(40)
        pred = reconstruction(net(x.masked_fill(mask[:, None, :], 0))).reshape_as(x)
        loss = ((pred - x).square() * mask[:, None, :]).sum() / (len(x) * 40 * 6)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return net.state_dict(), losses, reconstruction.state_dict()


def fit(seed, x, y, test, initial=None, frozen=False):
    y = np.asarray(y, dtype=np.int64)
    classes = np.unique(y)
    if not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Training classes missing")
    model = Decoder(seed, len(classes))
    if initial is not None:
        model.encoder.load_state_dict(initial)
    if frozen:
        model.encoder.requires_grad_(False)
        model.encoder.eval()
    scale = rms(x)
    train = torch.from_numpy(x / scale)
    labels = torch.from_numpy(y)
    weights = torch.tensor(len(y) / (len(classes) * np.bincount(y)), dtype=torch.float32)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.001)
    rng = np.random.default_rng(seed + 101)
    torch.manual_seed(seed + 202)
    loss_curve = []
    for _ in range(6):
        losses = []
        for rows in np.array_split(rng.permutation(len(y)), int(np.ceil(len(y) / 32))):
            logits = model(train[rows])
            loss = nn.functional.cross_entropy(logits, labels[rows], weight=weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        loss_curve.append(float(np.mean(losses)))
    model.eval()
    with torch.inference_mode():
        probs = torch.softmax(model(torch.from_numpy(test / scale)), 1).numpy()
    return probs, loss_curve


def masked_diagnostic(seed, initial, head, train, hold):
    net = Encoder()
    net.load_state_dict(initial)
    net.eval()
    rec = nn.Linear(96, 1200)
    rec.load_state_dict(head)
    x = torch.from_numpy(hold / rms(train))
    with torch.inference_mode():
        masked = x.clone()
        masked[:, :, 80:120] = 0
        pred = rec(net(masked)).reshape_as(x)
        return float((pred[:, :, 80:120] - x[:, :, 80:120]).square().mean()), float(
            x[:, :, 80:120].square().mean()
        )
