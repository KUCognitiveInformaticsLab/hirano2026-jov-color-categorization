#!/usr/bin/env bash
# Run every analysis of the paper in dependency order: main experiment, then Online1 and Online2.
# Usage (from the repository root):  bash run_all.sh [python-executable]
# Scripts that need the stimulus images (stimuli/images/, not distributed) are skipped if the images are absent.
# Each script's console output is written to logs/<script>.log.
set -u
PY="${1:-python}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
export MPLBACKEND=Agg
FAILED=()

have_images() { [ -d "$ROOT/stimuli/images/dress_hue+250" ]; }

run() {  # run <dir> <script> [images]
  local dir="$1" script="$2" needs="${3:-}"
  if [ "$needs" = "images" ] && ! have_images; then
    echo "SKIP  $script  (needs stimuli/images/)"; return
  fi
  echo "RUN   $script"
  ( cd "$ROOT/$dir" && "$PY" "$script" ) > "$ROOT/logs/${script%.py}.log" 2>&1 \
    || { echo "FAIL  $script  (see logs/${script%.py}.log)"; FAILED+=("$script"); }
}

mkdir -p "$ROOT/logs"

# 1. Monitor measurements (Tables 1, 4-7, Figure A.1)
M=analysis/main
A=analysis/main/additional
run $M Fig_MonitorGamut_PolarPlot.py
run $M Fig_AppendixA_MeasuredChromaticity.py
run $A monitor_model.py
run $A common_axis.py

# 2. Boundary estimation (writes data/main/derived/) and the main results
run $M Fig_CSP_DistributionAndSTD.py
run $M Fig_OriginalPerception_CSP_Boxplot.py
run $M Fig_OriginalPerception_CorrelationProfile.py
run $M Stats_QuasiOriginal_DressShoe.py
run $M Fig_IndividualDiff_WithinHue.py
run $M Fig_IndividualDiff_WithinObject.py
run $M Fig_PerceptualType_Proportion.py
run $M Fig_QuasiOriginal_ChromaticityOverlay.py images

# 3. Measurement noise, object vs control, daylight axis, correlations (Tables 2, 3; Figures 6, 7)
run $A reliability.py
run $A daylight_and_partial.py
run $A object_vs_control_pooled.py
run $A object_vs_control_by_hue.py
run $A se_clamped_vs_unclamped.py
run $A sim_variance_decomposition.py
run $A shoe_original_groups.py
run $A corr_hue_slope.py
run $A quasi_original_check.py images
run $A figures_boundaries.py
run $A figures_illustration.py
run $A paper_numbers.py
run $A registered_tests.py

# 4. Online1 (Appendix D)
run online/online1/analysis online1_analysis.py
mv -f "$ROOT/logs/registered_tests.log" "$ROOT/logs/registered_tests_laboratory.log" 2>/dev/null
run online/online1/analysis registered_tests.py
if command -v pdfjam >/dev/null; then run online/online1/figures online1_figures.py
else echo "SKIP  online1_figures.py  (needs pdfjam, part of TeX Live)"; fi

# 5. Online2 (Appendix D; uses the Online1 output)
run online/online2/analysis online2_analysis.py
run online/online2/figures online2_figures.py

echo
if [ ${#FAILED[@]} -eq 0 ]; then echo "All scripts finished."; else echo "Failed: ${FAILED[*]}"; exit 1; fi
