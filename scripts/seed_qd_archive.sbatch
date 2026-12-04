#!/bin/bash
# Copy the finished CEM archive into the QD workflow tree.
#SBATCH --job-name=100ms-fh-qds
#SBATCH --account=mehta
#SBATCH --partition=mehta
#SBATCH --mem=2G
#SBATCH --time=0:05:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=/share/mehta/zx296/slurm_jobs/seed-qd-%j.out
#SBATCH --error=/share/mehta/zx296/slurm_jobs/seed-qd-%j.err

set -euo pipefail
qd_root="${QD_ROOT:?QD_ROOT is required}"
cem_archive="${CEM_ARCHIVE:?CEM_ARCHIVE is required}"
mkdir -p "${qd_root}"
cp -f "${cem_archive}" "${qd_root}/base_2000.npz"
echo "copied ${cem_archive} -> ${qd_root}/base_2000.npz"
