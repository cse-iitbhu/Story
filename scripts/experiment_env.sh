#!/usr/bin/env bash
# Shared defaults for the paper launchers. Source this file after setting X_P.
export VISTORYBENCH_ROOT="${X_VB:-$X_P/vistorybench}"
export PYTHONPATH="${OMNIGEN2_ROOT:-$X_P/OmniGen2}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export SHOTTREE_SEED_PER_SHOT=1 SHOTTREE_OFFLOAD=1
export SHOTTREE_DRG_CTX=1.0 SHOTTREE_EXACT=1
export SHOTTREE_ROUTE_NORM=z SHOTTREE_ROUTE_MARGIN=1.0

# Development shots used by the ablation launchers.
ALL='02:3,5,7,9,10;03:3,6,7,8,9,11,12,13,14,15,16;04:1,2,3,6,7,8,9,10,11,12,14,16;05:4,5,6,7,8,9;06:3,5'
