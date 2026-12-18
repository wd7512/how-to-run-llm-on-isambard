#!/bin/bash
# Shared settings, sourced by every script.
# Pick a model with  MODEL=<name> sbatch scripts/0X_...  (default dsv41); each model is a
# small file in scripts/models/. To add one, copy a file there and change four lines.
# $SCRATCHDIR is set for you on Isambard-AI (see brics/userenv); jobs inherit it.
: "${SCRATCHDIR:?SCRATCHDIR is not set - run on an Isambard-AI login node or load brics/userenv}"

export MODEL="${MODEL:-dsv41}"
_CFG_DIR="$(dirname "${BASH_SOURCE[0]}")"
# shellcheck disable=SC1090
source "$_CFG_DIR/models/$MODEL.env" || { echo "unknown MODEL=$MODEL (see scripts/models/)"; return 1; }

# MODE: bench (default; the benchmark this guide reports), check (scripts/check_agent_api.py against the server, then
# stop) or serve (stay up for other jobs until logs/run_<job>/STOP exists or the time cap). Only check and serve take
# MAX_LEN_OVERRIDE, SERVE_EXTRA_ARGS (more vLLM flags) and TIME_LIMIT_OVERRIDE, so a benchmark always uses the model file.
export MODE="${MODE:-bench}"
case "$MODE" in bench|check|serve) ;; *) echo "MODE must be bench, check or serve (got $MODE)"; return 1 ;; esac
if [ "$MODE" = bench ]; then
  [ -z "${MAX_LEN_OVERRIDE:-}${SERVE_EXTRA_ARGS:-}${TIME_LIMIT_OVERRIDE:-}" ] \
    || { echo "MAX_LEN_OVERRIDE, SERVE_EXTRA_ARGS and TIME_LIMIT_OVERRIDE need MODE=check or MODE=serve"; return 1; }
else
  [ -n "${MAX_LEN_OVERRIDE:-}" ] && export MAX_LEN="$MAX_LEN_OVERRIDE"
  [ -n "${SERVE_EXTRA_ARGS:-}" ] && export VLLM_EXTRA_ARGS="$VLLM_EXTRA_ARGS $SERVE_EXTRA_ARGS"
  [ -n "${TIME_LIMIT_OVERRIDE:-}" ] && export TIME_LIMIT="$TIME_LIMIT_OVERRIDE"
fi
export MODEL_DIR="$SCRATCHDIR/models/$(basename "$MODEL_REPO")"

# Pinned arm64 image (vllm/vllm-openai:latest as pulled on 2026-11-15: vLLM 0.33.0,
# torch 2.14, CUDA 13.0). Tags move, the digest does not.
export IMAGE_REF="docker://vllm/vllm-openai@sha256:e3481489818d3e563cae517b84ab959cc8b69f85a9fbb771c189140131ffc65c"
export SIF="$SCRATCHDIR/containers/vllm-0.33.0-arm64.sif"

# Bump when node_entry.sh or the benchmark changes in a way that affects results; it invalidates every
# model's "up to date" check (scripts/confighash.py), so run.sh re-runs them.
export RUN_VERSION=1

# A model's file may set MODEL_IMAGE and MODEL_SIF to use a different container (e.g. a vendor-built image).
[ -n "${MODEL_IMAGE:-}" ] && export IMAGE_REF="$MODEL_IMAGE" SIF="$SCRATCHDIR/containers/${MODEL_SIF:?set MODEL_SIF with MODEL_IMAGE}"

export HF_VENV="$SCRATCHDIR/envs/hfdl"
export HF_HOME="$SCRATCHDIR/hf"
