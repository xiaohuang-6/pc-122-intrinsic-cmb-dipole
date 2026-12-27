#!/usr/bin/env bash
#SBATCH -J pc122-compute
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH -t 00:08:00
#SBATCH -o slurm_%j.out
#SBATCH -e slurm_%j.err

set -uo pipefail
# Optional site environment script: pass via ENV_SH=/path/to/env.sh sbatch ...
if [ -n "${ENV_SH:-}" ]; then
  # shellcheck source=/dev/null
  source "$ENV_SH"
fi
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
REPO_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"
echo "JOB_ID=${SLURM_JOB_ID:-local} NODE=$(hostname) START=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
RC=0
for s in scripts/prove_theorem_1.py scripts/prove_theorem_2.py scripts/prove_theorem_3.py scripts/prove_theorem_4.py scripts/run_slurm_computations.py; do
  echo "--- RUN $s ---"
  python3 -B "$s" || { echo "FAIL $s"; RC=1; }
done
if [ -f data/theorem_1_results.json ] && [ -f data/theorem_2_results.json ] && [ -f data/theorem_3_results.json ] && [ -f data/theorem_4_results.json ] && [ -f data/slurm_results.json ]; then
  echo "--- RUN audit_literature.py ---"
  python3 -B scripts/audit_literature.py || { echo "FAIL audit_literature.py"; RC=1; }
fi
echo "--- COMPILE+RUN crosscheck.cpp ---"
TMPBIN="$(mktemp "${TMPDIR:-/tmp}/crosscheck_XXXXXX")"
trap 'rm -f "$TMPBIN"' EXIT
g++ -std=c++17 -O2 -Wall -Wextra -Werror scripts/crosscheck.cpp -o "$TMPBIN" && "$TMPBIN" > /dev/null || { echo "FAIL cpp"; RC=1; }
echo "DONE=$(date -u +%Y-%m-%dT%H:%M:%SZ) RC=$RC"
exit $RC
