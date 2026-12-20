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
    [ -f "$f" ] || continue
    while IFS= read -r p; do
        p="${p/#\~/$HOME}"; p="${p//\$\{HOME\}/$HOME}"; p="${p//\$HOME/$HOME}"; p="${p//\$\{USER\}/$USER}"; p="${p//\$USER/$USER}"
        [[ $p == *'$'* ]] && continue
        timeout 10 test -e "$p" || bad "$f names $p, which does not exist"
    done < <(grep -vE '^[[:space:]]*#' "$f" | grep -oE '(\$\{?HOME\}?|~/|/home/|/beegfs|/cluster/)[^][:space:]:"'\''=;)(]*' | sort -u)
done

echo "== conda"
for env in "$CONDA" "$CONDA"/envs/*; do
    [ -f "$env/bin/pip" ] || continue
    py=$(head -3 "$env/bin/pip" | grep -oE '/[^ "]*/python[0-9.]*' | head -1)  # the python path pip was installed with
    if ! timeout 10 test -e "$py"; then bad "$(basename "$env"): pip starts $py, which is gone; rebuild this environment"
    elif run 60 "$env/bin/pip" --version; then ok "$(basename "$env"): $OUT"
    else bad "$(basename "$env"): pip: $OUT"; fi
done
if run 300 bash -c 'source bash_scripts/env.sh && python -c "import torch, cv2, decord, onnxruntime, insightface; print(\"torch\", torch.__version__, \"GPU\", torch.cuda.is_available())"'
then ok "env.sh: $OUT"; else bad "env.sh: $OUT"; fi

echo "== files and data"
cache=$(sed -n 's/^cache_dir: *//p' configs/train_motion.yaml)
for p in runs/mbes/round4.pt runs/latent/pca.pt third_party/LivePortrait/pretrained_weights \
         third_party/syncnet_python/data/syncnet_v2.model third_party/fvd/i3d_torchscript.pt \
         third_party/insightface_full/models/buffalo_l/w600k_r50.onnx "$CONDA/envs/gl/lib" \
         "/cluster/hdd/users/$USER/HDTF/crops512" "$cache/norm42.pt" "$cache/openness.json" \
         "$(sed -n 's/^sync_offsets: *//p' configs/train_motion.yaml)"; do
    exists "$p"
done

echo "== Slurm"
if run 30 bash -c 'sinfo -h -p ifn -o %G | grep -m1 a100_80gb'; then ok "ifn: $OUT"; else bad "no a100_80gb in partition ifn: $OUT"; fi

echo
if [ $FIX = 0 ]; then echo "All checks passed."; else echo "$FIX to fix (see the FIX lines)."; fi
