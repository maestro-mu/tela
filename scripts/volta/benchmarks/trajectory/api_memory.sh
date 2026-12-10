#!/usr/bin/env bash
set -euo pipefail
exec build-phase3a/test_volta_trajectory_api \
 /home/mune/ComfyUI/models/diffusion_models/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix_int8.safetensors \
 build-phase3a/safety-fixture "/dev/shm/tela-phase3a-api-$BASHPID"
