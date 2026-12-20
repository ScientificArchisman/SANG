#!/bin/bash
# Checks the cluster setup SANG needs: shell config, conda, files, data, Slurm. Every probe has a timeout, so a hanging
# conda or disk prints TIMEOUT.
#   bash bash_scripts/check_cluster.sh
cd "$(dirname "${BASH_SOURCE[0]}")/.."
CONDA="$HOME/miniconda3"
FIX=0
ok()     { echo "  ok   $*"; }
bad()    { echo "  FIX  $*"; FIX=$((FIX + 1)); }
exists() { if timeout 10 test -e "$1"; then ok "$1"; else bad "missing $1"; fi; }
run()    { local s=$1; shift; OUT=$(timeout "$s" "$@" 2>&1); local rc=$?; [ $rc = 124 ] && OUT="TIMEOUT after $s s"; OUT=${OUT##*$'\n'}; return $rc; }

echo "== shell config ($(whoami)@$(hostname))"
for v in TMPDIR HF_HOME TORCH_HOME XDG_CACHE_HOME PIP_CACHE_DIR CONDA_PKGS_DIRS; do
    [ -z "${!v:-}" ] && continue
    if timeout 10 test -w "${!v}"; then ok "$v=${!v}"; else bad "$v=${!v} is missing or not writable"; fi
done
for f in ~/.bashrc ~/.profile ~/.zshrc ~/.condarc; do
    grep -qE '^[^#]*/beegfs' "$f" 2>/dev/null && bad "$f still names /beegfs: $(grep -nE '^[^#]*/beegfs' "$f" | head -3)"
done

echo "== conda"
if run 60 "$CONDA/bin/python" -c 'print("base python starts")'; then ok "$OUT"; else bad "base python: $OUT"; fi
if run 300 bash -c 'source bash_scripts/env.sh && python -c "import ctypes, torch, cv2, decord, onnxruntime, insightface; ctypes.CDLL(\"libEGL.so.1\"); ctypes.CDLL(\"libGLESv2.so.2\"); print(\"torch\", torch.__version__, \"GPU\", torch.cuda.is_available())"'
then ok "env.sh: $OUT"; else bad "env.sh: $OUT"; fi

echo "== files and data"
cache=$(sed -n 's/^cache_dir: *//p' configs/train_motion.yaml)
for p in runs/mbes/round4.pt runs/latent/pca.pt third_party/LivePortrait/pretrained_weights \
         third_party/syncnet_python/data/syncnet_v2.model third_party/fvd/i3d_torchscript.pt \
         third_party/insightface_full/models/buffalo_l/w600k_r50.onnx \
         "/cluster/hdd/users/$USER/HDTF/crops512" "$cache/norm42.pt" "$cache/openness.json" \
         "$(sed -n 's/^sync_offsets: *//p' configs/train_motion.yaml)"; do
    exists "$p"
done

echo "== Slurm"
nodes=$(timeout 30 sinfo -h -p ifn -N -o '%N %G %t' | grep a100_80gb)
if [ -n "$nodes" ]; then ok "A100-80GB nodes in ifn:"; echo "$nodes" | sed 's/^/         /'; else bad "no A100-80GB node in partition ifn"; fi

echo
if [ $FIX = 0 ]; then echo "All checks passed."; else echo "$FIX to fix (see the FIX lines)."; fi
