# Experiments

This branch holds the evaluation code and the experiments in progress.
New ideas start here, and code moves to `main` once it has passed its tests.
The commands below run on the cluster from the repository root, and every job goes through `bash_scripts/run.sh`.

## Setup

Run the installation once on the login node.
It installs LivePortrait, SyncNet, the ArcFace, I3D and Inception models for the metrics, and runs the tests.

```bash
bash bash_scripts/env.sh install
```

`bash_scripts/env.sh` points `SANG_DATA` at the shared TalkVid folder and keeps the Hugging Face Hub offline inside jobs.
The motion cache, the sync offsets and the motion latent `runs/latent/pca.pt` already exist there, so training can start right away.
The preprocessing steps that build them are in the README of `main`.

The HDTF commands below use this folder, so set it in your shell first.

```bash
HDTF=/cluster/hdd/users/$USER/HDTF
```

## 1. Ditto on HDTF

This experiment reproduces Ditto's metrics on our frozen HDTF test set of 75 clips in `configs/hdtf_test.csv`.
Download HDTF on the login node, because YouTube is not reachable from the GPU nodes.
Run the same command again to resume after a failure.

```bash
pip install yt-dlp
python scripts/data/download_hdtf.py --out $HDTF --workers 4
```

Install Ditto into its own conda environment, also on the login node.

```bash
bash bash_scripts/install_ditto.sh
```

Generate the Ditto videos in the Ditto environment, and then score them with the same metric code that SANG uses.

```bash
SANG_ENV=ditto sbatch --time=08:00:00 bash_scripts/run.sh scripts/eval/ditto_hdtf.py --data $HDTF
sbatch --time=08:00:00 bash_scripts/run.sh scripts/eval/eval_hdtf.py --data $HDTF --rows real ditto --real-stats --name ditto
```

The scores land in `results/hdtf/ditto/summary.json`.
Ditto animates the first 10 seconds of each clip without extra footage, so compare it with a SANG run that starts at second 0.

```bash
sbatch --time=16:00:00 bash_scripts/run.sh scripts/eval/eval_hdtf.py --data $HDTF --ckpt runs/mbes/round4.pt --rows sang --real-stats --sampler g=2,steps=6 --name r4_start0_s0
```

## 2. Training the latest model

The latest model is a flow model trained on TalkVid and then fine-tuned with energy scores in three runs.
Every job preloads 97 hours of TalkVid, so it needs 128 GB of memory.

```bash
sbatch --mem=128gb bash_scripts/run.sh scripts/train/train_motion.py out_dir=runs/demo
```

Each fine-tuning run writes one checkpoint per round and stops when the head or mouth motion moves away from the real data.
Its last log line names the round to continue from.
The round numbers below are the ones the current best model used, so check them against the logs of a new run.

```bash
sbatch --mem=128gb bash_scripts/run.sh scripts/train/train_set.py gen=runs/demo/last.pt score=es out_dir=runs/set_es
sbatch --mem=128gb bash_scripts/run.sh scripts/train/train_set.py gen=runs/set_es/round5.pt score=es eval_batches=32 out_dir=runs/set_es2
sbatch --mem=128gb bash_scripts/run.sh scripts/train/train_set.py gen=runs/set_es2/round2.pt score=mbes eval_batches=32 out_dir=runs/mbes
```

The final model is `runs/mbes/round4.pt`.
This recipe does not include the footage guidance, which is still in development.

## 3. Evaluating the latest model

### HDTF

The main HDTF result evaluates the 10 seconds that start at second 60 of each clip.
The model reads the 30 seconds before that segment as footage of the person.
Run both seeds and give every run a new name, because the script resumes any run whose name already exists.

```bash
E="bash_scripts/run.sh scripts/eval/eval_hdtf.py --data $HDTF --ckpt runs/mbes/round4.pt --rows sang --real-stats --sampler g=2,steps=6 --start 60 --demo 30"
sbatch --time=16:00:00 $E --seed 0 --name r4_s60_d30_s0
sbatch --time=16:00:00 $E --seed 1 --name r4_s60_d30_s1
```

Each run writes FID, FVD, CSIM, LSE-C, LSE-D, lip CCC, head motion and blink rate to `results/hdtf/<name>/summary.json`.
The paired script compares runs on the same clips, with the first run as the reference.

```bash
python scripts/eval/paired.py r4_s60_d30_s0 other_run_s0
```

### TalkVid

TalkVid is evaluated on validation speakers that training never sees.
A fine-tuning run with zero rounds only prints its evaluation line, which compares the head and mouth motion with the real motion while the model reads footage of each person.

```bash
sbatch --mem=128gb bash_scripts/run.sh scripts/train/train_set.py gen=runs/mbes/round4.pt rounds=0 eval_batches=32 out_dir=runs/eval_r4
```

The naturalness script measures lip sync, lip closures and blinks on 300 validation clips without footage.
It needs `openness.json` in the motion cache, which `scripts/eval/calibrate_openness.py` writes.

```bash
sbatch bash_scripts/run.sh scripts/eval/naturalness.py --ckpt runs/mbes/round4.pt --sync-offsets /cluster/nvme/projects/ifn/shared/li_shared/archi_data/talkvid/preprocessed/sync_offsets_c10.json --variants g=2,steps=6 --name r4
```

## Current experiment

Gate G-C of `reports/SANG JEPA world models at inference.md` and step 1 of `reports/SANG footage prior test time loop.md`: does giving each person the right head motion lower FVD and jitter, and where does r4's motion gap sit?
`--oracle` adds rows `sang+<arm>` that render r4's motion (same seed) after an evaluation-only edit (`oracle_edit` in `scripts/eval/eval_hdtf.py`):

- `hs_real`, `hs_foot`, `hs_swap`: head-rotation deviations rescaled to the real segment's, the footage's, or another person's footage std.
- `ot_real`, `ot_foot`, `ot_pop`, `ot_swap`: the head moved to the motion spectrum of the real segment, the footage (the method), the average person or another person's footage, with the least change (`sang/model/head_law.py`). The run first fits the population's laws and the shrinkage on TalkVid's validation speakers and prints them in the `head laws` line.
- `rot`, `rotrev`, `mouth`, `eyes`: the real segment's rotation, the same played backwards, its mouth or its eyes swapped in.

```bash
GC="--data $HDTF --ckpt runs/mbes/round4.pt --sampler g=2,steps=6 --start 60 --demo 30 --rows sang --real-stats --oracle hs_real hs_foot hs_swap ot_real ot_foot ot_pop ot_swap rot rotrev mouth eyes"
sbatch --time=16:00:00 bash_scripts/run.sh scripts/eval/eval_hdtf.py $GC --seed 0 --name gc_s0
sbatch --time=16:00:00 bash_scripts/run.sh scripts/eval/eval_hdtf.py $GC --seed 1 --name gc_s1
```

FVD pass: `ot_foot` at least 1.0 below `sang` on both seeds, and at least 0.5 below `ot_swap`.
Jitter pass, even without an FVD gain: on both seeds `rot_rev` closes at least 40 % of the gap between `sang` and `real_rot_rev`, FVD is not worse, LSE-C stays within 0.05 and CSIM within 0.005. Watch the videos, above all at the largest head turns: slow turns can overshoot.
On the Mac, with 5 s of footage and the shrinkage fitted on other people, `rot_rev` went from 3.06 / 3.01 to 2.14 / 2.17 (real 1.33, two seeds). FVD is not known yet.
If both `ot_real` and `hs_real` gain less than 1.0 FVD on both seeds, motion-side HDTF FVD work stops and the renderer oracle comes next.

```bash
for s in gc_s0 gc_s1; do python scripts/eval/paired.py ${s}:sang{,+hs_real,+hs_foot,+hs_swap,+ot_real,+ot_foot,+ot_pop,+ot_swap,+rot,+rotrev,+mouth,+eyes}; done
```

The earlier shape-locked SPADE calibration (`--calib`, runs `spc_gt`, `spc_s0`, `spc_s1`) has no recorded result; check `results/hdtf/spc_*` on the cluster.

## Moving work between branches

Run the tests before every commit.

```bash
python -m pytest tests -q
```

To bring a finished change to `main`, check out `main` and take the files or commits you need from `dev`.
Then merge `main` back into `dev`, so the two branches stay in step.

```bash
git checkout main
git checkout dev -- sang/model/flow.py
git commit -m "Describe the change"
git push origin main
git checkout dev
git merge main
```
