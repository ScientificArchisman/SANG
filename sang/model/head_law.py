"""Move a generated head to a person's motion spectrum with the least change.

The head is 5 columns of sang.model.target.wide: pitch, yaw, roll, t_x, t_y, each divided by its population rms
velocity. A law is its 5x5 covariance in 4 frequency bands (0-1, 1-3, 3-6, 6-12.5 Hz). Per band the Gaussian optimal
transport map from the generated law Q to the target law P, T = Q^-1/2 (Q^1/2 P Q^1/2)^1/2 Q^-1/2, is the smallest
change with T Q T = P. T is real and symmetric, so nothing is delayed.

A law measured on n frames is shrunk towards the population's, (n C + k P0) / (n + k). `fit` learns k per band on
validation speakers (never trained on): for footage, how well it predicts another clip of the same person; for a
generated clip, how well it predicts a second draw for the same audio.
"""
import copy
from pathlib import Path

import torch
import torch.nn.functional as F

HEAD = [0, 1, 2, 66, 67]
WIN, HOP = 64, 32
BINS = [3, 5, 8, 17]


def law(x: torch.Tensor, n: int) -> torch.Tensor:
    """Head motion [T, 5] -> [4, 5, 5]. Cut into pieces of n frames, each around its own mean, so that long footage
    does not count drifts a clip of n frames cannot show."""
    n = min(n, len(x))
    x = x.unfold(0, n, n)
    x = (x - x.mean(-1, keepdim=True)).unfold(-1, WIN, HOP)
    f = torch.fft.rfft(x * torch.hann_window(WIN).to(x)).transpose(1, 2).flatten(0, 1)
    return torch.stack([(b @ b.mH).real.mean(0) / b.shape[-1] for b in f.split(BINS, -1)])


def shrink(C: torch.Tensor, n, P0: torch.Tensor, k) -> torch.Tensor:
    """Laws C [.., 4, 5, 5] measured on n [..] frames, pulled to P0 as if it were k ([4] or one number) frames."""
    n = torch.as_tensor(n).to(C)[..., None]
    w = (n / (n + k))[..., None, None]
    return w * C + (1 - w) * P0


def _power(S: torch.Tensor, p: float) -> torch.Tensor:
    e, V = torch.linalg.eigh(S)
    return (V * e.clamp_min(1e-6)[..., None, :] ** p) @ V.mH


def transport(h: torch.Tensor, Q: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """h [n, 5] with law Q -> [n, 5] with law P; the mean stays."""
    r, i = _power(Q, 0.5), _power(Q, -0.5)
    T = (i @ _power(r @ P @ r, 0.5) @ i).repeat_interleave(torch.tensor(BINS, device=h.device), 0)
    n, mu = len(h), h.mean(0)
    x = F.pad((h - mu).T[None], (WIN, WIN + -n % HOP), mode="reflect")[0]
    kw = dict(n_fft=WIN, hop_length=HOP, window=torch.hann_window(WIN).to(h))
    s = torch.einsum("fcd,dfw->cfw", T.to(torch.complex128), torch.stft(x, return_complex=True, **kw))
    return torch.istft(s, length=x.shape[1], **kw)[:, WIN:WIN + n].T + mu


def strength(C: torch.Tensor, n: torch.Tensor, P0: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per band the k (frames) whose shrunk laws C [N, 4, 5, 5] give the laws `target` of the same N people the
    highest likelihood. [4]"""
    grid = 2.0 ** torch.arange(2, 16)
    S = torch.stack([shrink(C, n, P0, float(k)) for k in grid])
    ll = -torch.logdet(S) - torch.linalg.solve(S, target).diagonal(dim1=-2, dim2=-1).sum(-1)
    return grid.to(C)[ll.sum(1).argmax(0)]


@torch.no_grad()
def fit(talker, cfg: dict, n: int, footage: int = 750) -> dict:
    """The population laws of real (P0) and generated (Q0) heads, both strengths k and the unit, from clips of n
    frames of the validation speakers of cfg (configs/train_motion.yaml), with another clip of the video as footage."""
    from torch.utils.data import DataLoader
    from sang.data.dataset import MotionWindows, split_by_speaker
    from sang.data.paths import load_index
    from sang.data.sync import SyncOffsets, clip_key
    from sang.model.flow import generate
    so = SyncOffsets.load(cfg["sync_offsets"])
    rows, _ = so.filter(split_by_speaker(load_index(Path(cfg["cache_dir"])), cfg["val_frac"], cfg["seed"])[1])
    lead, k, enc = talker.cfg["prefix"], talker.model.t_dim, talker.latent.encode
    ds = MotionWindows(rows, n, lead, copy.deepcopy(talker.norm).cpu(), 1, fixed=True, demo=footage, demo_min=footage,
                       shifts={clip_key(r): so.shift(r) for r in rows})
    g = torch.Generator(device=talker.dev).manual_seed(0)
    foot, real, gen, gen2 = [], [], [], []
    for b in DataLoader(ds, 32):
        b = {key: v[b["demo_keep"]].to(talker.dev) for key, v in b.items()}
        foot += [m[ok][:, HEAD].double() for m, ok in zip(b["demo_motion"], b["demo_mask"])]
        real += list(b["target"][..., HEAD].double())
        tokens = talker.model.encode_demo({**b, "demo_motion": enc(b["demo_motion"], k)})
        start = enc(torch.zeros_like(b["prefix"]), k)  # the photo's own pose, as Talker.run starts
        for out in (gen, gen2):
            u = generate(talker.model, b["audio"], b["ref"], n, window=talker.cfg["frames"], n_prefix=lead, generator=g,
                         start=start, demo=tokens, **talker.sampler)
            out += list(talker.latent.decode(u)[..., HEAD].double())
    unit = torch.cat([h.diff(dim=0) for h in real]).pow(2).mean(0).sqrt()
    Cf, Cr, Cg, Cg2 = (torch.stack([law(h / unit, n) for h in hs]) for hs in (foot, real, gen, gen2))
    P0, Q0, nf = Cr.mean(0), Cg.mean(0), torch.tensor([len(h) for h in foot])
    laws = {"unit": unit, "P0": P0, "Q0": Q0, "k_foot": strength(Cf, nf, P0, Cr),
            "k_gen": strength(Cg, torch.full((len(Cg),), n), Q0, Cg2)}
    rms = lambda C: C.diagonal(dim1=-2, dim2=-1).sum(-1).sqrt()
    show = lambda v: " ".join(f"{x:.2f}" for x in v.tolist())
    print(f"head laws from {len(real)} clips of unseen speakers with {nf.double().mean() / 25:.1f} s of footage; per band "
          f"(0-1, 1-3, 3-6, 6-12.5 Hz): prior strength in s, footage {show(laws['k_foot'] / 25)}, generated "
          f"{show(laws['k_gen'] / 25)}; rms generated / real {show(rms(Q0) / rms(P0))}", flush=True)
    return laws


def match(h: torch.Tensor, laws: dict, target: torch.Tensor | None = None, prior: bool = True) -> torch.Tensor:
    """Generated head h [n, 5] moved to the law of the head motion target [T, 5] (None: the population's), itself
    shrunk towards the population unless prior=False."""
    dtype, n, u, P0 = h.dtype, len(h), laws["unit"], laws["P0"]
    h, P = h.double() / u, P0
    if target is not None:
        P = law(target.to(u) / u, n)
        if prior:
            P = shrink(P, len(target), P0, laws["k_foot"])
    return (transport(h, shrink(law(h, n), n, laws["Q0"], laws["k_gen"]), P) * u).to(dtype)
