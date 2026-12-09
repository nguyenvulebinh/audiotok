# Pin the audiotok conda env for every campaign script (sourced, not executed).
#
# Puts $AUDIOTOK_ENV/bin first on PATH instead of relying on `conda activate`,
# which is a no-op when CONDA_DEFAULT_ENV is inherited and is unavailable under
# cron. The sanity check only looks for files (no `import torch`): home, the env
# and the data live on NFS, which stalls under load, and a heavy import on every
# script start makes those stalls worse.
# Expects RECIPE_DIR and ICEFALL_ROOT to be set by the caller.

AUDIOTOK_ENV="${AUDIOTOK_ENV:-$HOME/miniconda3/envs/audiotok}"
export PATH="$AUDIOTOK_ENV/bin:$HOME/.local/bin:${PATH:-}:/usr/local/bin:/usr/bin:/bin"
export CONDA_PREFIX="$AUDIOTOK_ENV"
export CONDA_DEFAULT_ENV=audiotok
export AUDIOTOK_PYTHON="$AUDIOTOK_ENV/bin/python3"
if [ ! -x "$AUDIOTOK_PYTHON" ]; then
  echo "env.sh: $AUDIOTOK_PYTHON not found" >&2
  exit 1
fi
for _m in torch k2 lhotse kaldialign sentencepiece; do
  if ! compgen -G "$AUDIOTOK_ENV/lib/python3*/site-packages/${_m}*" >/dev/null; then
    echo "env.sh: python package '$_m' missing in $AUDIOTOK_ENV" >&2
    exit 1
  fi
done
unset _m
