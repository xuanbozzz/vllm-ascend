#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
C="${ASCEND_HOME_PATH:?Source the CANN environment before building}"
A=$C/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/common
K=$A/blaze/gemm/kernel/kernel_wqgmm_mix_weight_prologue.h
sha256sum "$K"
python3 addr_patch.py "$K"
bisheng -x asc --npu-arch=dav-3510 -O3 -std=c++17 -fPIC -shared -I"$A" -I"$A/tensor_api/include" -I"$C/include" \
  -L"$C/lib64" -lascendcl -lruntime -o libboth.so both.asc
nm -D libboth.so |grep -E ' T (first|second)'
