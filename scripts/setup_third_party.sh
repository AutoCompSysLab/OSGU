#!/bin/bash
# Fetch third-party code that OSGU depends on but does not redistribute.
#   - IGGT (instance-grounded geometry transformer): provides iggt/, sam2/, dataset_preprocess/
#   - Alpha-CLIP
# Usage: bash scripts/setup_third_party.sh
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP="${ROOT}/third_party"
mkdir -p "${TP}"

IGGT_COMMIT="bec6604"
ALPHA_CLIP_COMMIT="ef9262b"

if [ ! -d "${TP}/IGGT_official/.git" ]; then
    git clone https://github.com/lifuguan/IGGT_official.git "${TP}/IGGT_official"
fi
git -C "${TP}/IGGT_official" checkout -q "${IGGT_COMMIT}"

# OSGU needs a few small changes to IGGT (per-frame feature access for chunked
# inference). They are shipped as a patch against the pinned commit.
if git -C "${TP}/IGGT_official" apply --check "${ROOT}/patches/iggt.patch" 2>/dev/null; then
    git -C "${TP}/IGGT_official" apply "${ROOT}/patches/iggt.patch"
    echo "Applied patches/iggt.patch"
elif git -C "${TP}/IGGT_official" apply --reverse --check "${ROOT}/patches/iggt.patch" 2>/dev/null; then
    echo "patches/iggt.patch already applied"
else
    echo "ERROR: patches/iggt.patch does not apply to IGGT_official@${IGGT_COMMIT}" >&2
    exit 1
fi

if [ ! -d "${TP}/AlphaCLIP/.git" ]; then
    git clone https://github.com/SunzeY/AlphaCLIP.git "${TP}/AlphaCLIP"
fi
git -C "${TP}/AlphaCLIP" checkout -q "${ALPHA_CLIP_COMMIT}"

# Expose the IGGT packages at the repository root (symlinks, not tracked by git).
for pkg in iggt sam2 dataset_preprocess; do
    ln -sfn "third_party/IGGT_official/${pkg}" "${ROOT}/${pkg}"
done

echo "Third-party code is ready under ${TP}"
