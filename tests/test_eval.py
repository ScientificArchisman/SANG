"""HDTF eval plumbing: the frozen test list, metrics and the results table. CPU only; no network, weights, decord
or data."""
import argparse
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from sang.eval.metrics import frechet


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "eval" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = _load("eval_hdtf")


def test_read_list_flags_missing_and_changed_files(tmp_path, capsys):
    (tmp_path / "crops512").mkdir()
    for s in ("X_0", "Y_0"):
        (tmp_path / "crops512" / f"{s}.mp4").write_bytes(s.encode())
    lines = ["clip,crop_rel,md5"] + [f"{s},crops512/{s}.mp4,{hashlib.md5(s.encode()).hexdigest()}" for s in ("X_0", "Y_0")]
    (tmp_path / "t.csv").write_text("\n".join(lines) + "\n")
    clips = ev.read_list(str(tmp_path / "t.csv"), tmp_path)
    assert [c.name for c in clips] == ["X_0.mp4", "Y_0.mp4"] and "WARNING" not in capsys.readouterr().out
    (tmp_path / "crops512" / "Y_0.mp4").write_bytes(b"changed")
    ev.read_list(str(tmp_path / "t.csv"), tmp_path)
    assert "1 changed" in capsys.readouterr().out


def test_the_shipped_test_list_has_75_clips_one_per_video():
    import csv
    rows = list(csv.DictReader(open(REPO / "configs/hdtf_test.csv", encoding="utf-8")))
    assert len(rows) == 75 and len({r["video"] for r in rows}) == 75


def test_frechet_and_paste_back():
    import torch
    from sang.render.pipeline import GpuPaster
    r = np.random.default_rng(0)
    a = r.normal(size=(400, 6))
    assert abs(frechet(a, a)) < 1e-3 and abs(frechet(a, a + 1) - 6) < 1e-2
    assert np.isnan(frechet(a[:1], a))
    M = np.array([[0.5, 0, 10], [0, 0.5, 20], [0, 0, 1.0]])
    out = GpuPaster(M, np.zeros((300, 300, 3), np.uint8), 512, device="cpu")(torch.full((1, 512, 512, 3), 255, dtype=torch.uint8))
    assert out.shape == (1, 300, 300, 3) and out[0, 150, 150, 0] == 255 and out[0, 5, 5, 0] == 0


def test_lse_survives_non_ascii_syncnet_output(tmp_path, monkeypatch):
    """Every HDTF clip was skipped with UnicodeDecodeError: syncnet's output was decoded with the node's
    ASCII locale. Progress-bar glyphs and even invalid bytes must not stop the three numbers parsing."""
    import sang.data.sync as bench
    fake = tmp_path / "syncnet_python"
    fake.mkdir()
    (fake / "run_pipeline.py").write_text(r"import sys; sys.stderr.buffer.write(b'faces \xe2\x96\x88\xe2\x96\x88 100% \xff\n')")
    (fake / "run_syncnet.py").write_text(
        r"import sys; sys.stderr.buffer.write(b'2026-10-07 10:01:02 INFO AV offset: \t-1 \xe2\x80\xa6\n"
        r"2026-10-07 10:01:02 INFO Min dist: \t7.25\n2026-10-07 10:01:02 INFO Confidence: \t6.50\n')")
    monkeypatch.setattr(bench, "SYNCNET", fake)
    assert bench.lse(tmp_path / "clip.mp4", tmp_path / "work") == (-1.0, 7.25, 6.5)
    made = tmp_path / "lse_auto"
    monkeypatch.setattr(bench.tempfile, "mkdtemp", lambda prefix: str(made))
    assert bench.lse(tmp_path / "clip.mp4") == (-1.0, 7.25, 6.5) and not made.exists()


def test_table():
    args = argparse.Namespace(name="l42", sampler="g=2,steps=6")
    rows = {"real": {"n_clips": 75, "m": {"LSE-C": 7.161, "CSIM": 0.9}},
            "gt_motion": {"n_clips": 75, "m": {"FID": 16.1, "FVD": 28.0}},
            "sang": {"n_clips": 75, "m": {"FID": 17.466, "FVD": 37.607, "LSE-C": 7.454}}}
    md = ev.markdown(rows, args).splitlines()
    assert md[0].startswith("| Method | n | FID | FVD | CSIM | LSE-C") and len(md) == 5
    assert md[2] == "| Real video | 75 | – | – | 0.900 | 7.161 | – | – | – |"
    assert md[3].startswith("| Real motion → LivePortrait (ceiling) | 75 | 16.100 | 28.000")
    assert md[4].startswith("| SANG-M (l42: g=2,steps=6) | 75 | 17.466 | 37.607 | – | 7.454")


def test_calibrated_rows_are_labelled_and_paired_gives_a_bootstrap_dfvd(tmp_path):
    args = argparse.Namespace(name="spc", sampler="g=2,steps=6")
    assert ev.label("sang+own", args) == "SANG-M (spc: g=2,steps=6), calibrated renderer: own"
    assert ev.label("gt_motion", args) == "Real motion → LivePortrait (ceiling)"
    pd = _load("paired")
    g = np.random.default_rng(0)
    feats = {c: (g.normal(size=(6, 4)), g.normal(size=(6, 4))) for c in "xyz"}
    for run, shift in (("ref", 0.0), ("same", 0.0), ("off", 3.0)):
        d = tmp_path / run / "clips" / "sang+own"
        d.mkdir(parents=True)
        for c, (gt, gen) in feats.items():
            np.savez(d / f"{c}.npz", i3d_gt=gt, i3d_gen=gen + shift)
    d = lambda r: pd.clip_dir(f"{r}:sang+own", tmp_path)
    assert pd.dfvd(d("ref"), d("same"), list("xyz"), n=20) == (0.0, 0.0, 0.0)
    delta, lo, hi = pd.dfvd(d("ref"), d("off"), list("xyz"), n=20)
    assert delta > 0 and lo <= delta <= hi


def test_oracle_edit_rescales_the_head_and_swaps_real_regions():
    import torch
    from sang.model.target import M_DIM, WIDE_REGIONS, to_target, wide
    g = torch.Generator().manual_seed(0)

    def motion(n, amp):
        m = torch.randn(n, M_DIM, generator=g)
        m[:, 0] = 1.0
        m[:, 1:4] = amp * torch.randn(n, 3, generator=g)
        return m

    m, real = motion(50, 3.0), {"m": motion(40, 6.0), "span": (5, 45)}
    out = ev.oracle_edit("hs_real", m, real)
    assert torch.isclose(ev.head_std(out), ev.head_std(real["m"]), rtol=1e-4)
    assert torch.allclose(to_target(out)[:, 3:], to_target(m)[:, 3:], atol=1e-4)  # the expression is untouched
    swap = motion(60, 9.0)
    assert torch.isclose(ev.head_std(ev.oracle_edit("hs_swap", m, real, swap=swap)), ev.head_std(swap), rtol=1e-4)
    w, r = wide(ev.oracle_edit("rot", m, real)), wide(real["m"])
    assert torch.allclose(w[5:45, :3], r[:, :3], atol=1e-4) and torch.allclose(w[:5], wide(m)[:5], atol=1e-4)
    w, mouth = wide(ev.oracle_edit("mouth", m, real)), WIDE_REGIONS["mouth"]
    assert torch.allclose(w[5:45][:, mouth], r[:, mouth], atol=1e-4) and torch.allclose(w[:, :3], wide(m)[:, :3], atol=1e-4)
    rev = wide(ev.oracle_edit("rotrev", m, real))[5:45, :3]
    assert torch.allclose(rev, r[:, :3].flip(0) - r[-1:, :3] + r[:1, :3], atol=1e-4)


def test_the_spectrum_arms_move_only_the_head_and_reversals_count_jitter():
    import torch
    from sang.model.head_law import HEAD, law
    from sang.model.target import M_DIM, wide
    g = torch.Generator().manual_seed(0)

    def motion(n, amp):
        m = torch.randn(n, M_DIM, generator=g)
        m[:, 0] = 1.0
        m[:, 1:6] = amp * torch.randn(n, 5, generator=g)
        return m

    m, real, foot, swap = motion(250, 3.0), {"m": motion(250, 1.0), "span": (0, 250)}, motion(750, 1.0), motion(750, 2.0)
    laws = {"unit": torch.ones(5).double(), "P0": law(wide(motion(5000, 1.5))[:, HEAD].double(), 250),
            "Q0": law(wide(motion(5000, 3.0))[:, HEAD].double(), 250), "k_foot": torch.full((4,), 100.0).double(),
            "k_gen": torch.full((4,), 100.0).double()}
    std, rest = {}, [c for c in range(69) if c not in HEAD]
    for arm in ("ot_real", "ot_foot", "ot_pop", "ot_swap"):
        w = wide(ev.oracle_edit(arm, m, real, foot, swap, laws))
        assert torch.allclose(w[:, rest], wide(m)[:, rest], atol=1e-3)
        std[arm] = float(w[:, HEAD].std(0).mean())
    assert abs(std["ot_real"] - 1.0) < 0.15 and std["ot_foot"] < std["ot_pop"] < std["ot_swap"] < 2.2
    zigzag = np.zeros((101, 3))
    zigzag[1::2, 0] = 1.0
    assert ev.reversals(zigzag) == 25.0 and ev.reversals(np.linspace(0, 50, 303).reshape(101, 3)) == 0.0
