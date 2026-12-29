#!/usr/bin/env bash
# Print the index of an idle GPU (under MAX_MB MiB used and MAX_UTIL % busy; least memory first),
# or fail. GPUs on shared machines run other users' jobs, and CUDA/Kit default to GPU 0, so pin runs:
#   CUDA_VISIBLE_DEVICES=$(scripts/free_gpu.sh) python ...
# Check again right before long runs: a GPU idle now may be taken minutes later.
MAX_MB="${MAX_MB:-1000}"
MAX_UTIL="${MAX_UTIL:-10}"
gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
  awk -F', *' -v mb="$MAX_MB" -v ut="$MAX_UTIL" '$2 < mb && $3 < ut {print $2, $1}' | sort -n | awk 'NR == 1 {print $2}')
if [ -z "$gpu" ]; then
  echo "free_gpu.sh: no idle GPU (MAX_MB=$MAX_MB, MAX_UTIL=$MAX_UTIL)" >&2
  exit 1
fi
echo "$gpu"
