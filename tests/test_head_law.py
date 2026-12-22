"""The head's spectrum map (sang.model.head_law): the map itself and its fit on a tiny motion cache. CPU only."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sang.data.dataset import fit_norm
from sang.model.head_law import fit, law, match, shrink, strength, transport
from sang.model.latent import MotionLatent
from test_motion_model import L, P, _model
from test_train_eval import make_cache


def _head(n, amp, seed=0):
    """A stationary 5-axis path: slow swings plus fast shake, with linked axes."""
    g = torch.Generator().manual_seed(seed)
    e, x = torch.randn(n + 200, 5, generator=g).double(), torch.zeros(n + 200, 5).double()
    for t in range(1, n + 200):
        x[t] = 0.95 * x[t - 1] + 0.3 * e[t]
    x += 0.2 * torch.randn(n + 200, 5, generator=g).double()
    x[:, 3] -= x[:, 0]
    return amp * x[200:]


def test_transport_gives_the_target_law_and_changes_nothing_when_the_laws_agree():
    h, P = _head(4000, 1.0), law(_head(4000, 3.0, 1), 4000)
    Q = law(h, 4000)
    assert torch.allclose(transport(h, Q, Q), h, atol=1e-6)
    y = transport(h, Q, P)
    size = lambda C: C.diagonal(dim1=-2, dim2=-1).sum(-1)
    assert torch.allclose(size(law(y, 4000)), size(P), rtol=0.15) and torch.allclose(y.mean(0), h.mean(0), atol=0.2)
    assert (size(law(y, 4000) - P).abs() < 0.2 * (size(Q) - size(P)).abs()).all()


def test_strength_trusts_a_measurement_only_when_people_differ():
    P0 = law(_head(20000, 1.0), 20000)
    n = torch.full((40,), 250)
    laws = lambda amp, s: torch.stack([law(_head(250, amp(i), s + i), 250) for i in range(40)])
    same, differ = lambda i: 1.0, lambda i: 0.4 + 0.1 * i
    k_same = strength(laws(same, 0), n, P0, laws(same, 100))
    k_differ = strength(laws(differ, 0), n, P0, laws(differ, 100))
    assert (k_differ < k_same).all()
    assert torch.allclose(shrink(P0 * 3, 100, P0, 100.0), P0 * 2)


def test_fit_on_a_cache_and_match(tmp_path):
    rows = make_cache(tmp_path, T=160)
    torch.manual_seed(0)
    talker = SimpleNamespace(cfg={"prefix": P, "frames": L}, dev="cpu", sampler={"cfg_audio": 2.0, "steps": 2},
                             model=_model(t_dim=69, audio_dim=1024, demo_tokens=4).eval(), norm=fit_norm(rows),
                             latent=MotionLatent.unpack(torch.load(tmp_path / "pca.pt")))
    cfg = {"cache_dir": str(tmp_path), "sync_offsets": str(tmp_path / "sync_offsets.json"), "val_frac": 1.0, "seed": 0}
    laws = fit(talker, cfg, 100, 120)
    assert laws["P0"].shape == laws["Q0"].shape == (4, 5, 5) and laws["k_foot"].shape == laws["k_gen"].shape == (4,)
    h = _head(100, 0.05).float()
    for target, prior in ((None, True), (_head(300, 0.1, 2), True), (_head(100, 0.1, 2), False)):
        y = match(h, laws, target, prior)
        assert y.shape == h.shape and y.dtype == h.dtype and torch.isfinite(y).all()
