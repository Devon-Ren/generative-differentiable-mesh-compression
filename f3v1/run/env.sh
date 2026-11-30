# f3v1 environment (sourced by the run scripts; no 'set -e' anywhere)
export MM=/scratch/zr2245/memory-medium
export F3=$MM/f3v1
export DATA=$MM/data
export OUT=$MM/out
export HF_HOME=/scratch/zr2245/hf-cache
export DA3_ENV=/scratch/zr2245/conda-envs/da3
mkdir -p $OUT
# v2 (2026-11-30): each env function forces its own interpreter to the front of PATH and verifies it.
# v1 bug: main_env then da3_env in one shell left the MeshSplatting .venv first in PATH -> DA3 was pip-installed into it.
main_env() {
  source /scratch/zr2245/anaconda3/etc/profile.d/conda.sh
  conda activate /scratch/zr2245/conda-envs/pmsh-cu126
  source /scratch/zr2245/meshsplatting-original-lossless-v1/.venv/bin/activate
  hash -r
  case "$(which python)" in /scratch/zr2245/meshsplatting-original-lossless-v1/.venv/*) ;; *) echo "FAILED: main_env: python is $(which python)";; esac
}
da3_env() {
  type deactivate >/dev/null 2>&1 && deactivate
  unset VIRTUAL_ENV
  source /scratch/zr2245/anaconda3/etc/profile.d/conda.sh
  conda activate $DA3_ENV
  export PATH=$DA3_ENV/bin:$PATH; hash -r
  [ "$(which python)" = "$DA3_ENV/bin/python" ] || echo "FAILED: da3_env: python is $(which python)"
}
fail() { echo "FAILED: $1"; [ -n "$2" ] && [ -f "$2" ] && { echo "---- last lines of $2 ----"; tail -n 30 "$2"; }; }
