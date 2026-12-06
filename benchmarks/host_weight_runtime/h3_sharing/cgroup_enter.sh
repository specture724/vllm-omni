#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Mount a read-only view of the fresh Slurm step cgroup.
set -euo pipefail
if [[ ${1:-} != --inside-private-namespace ]]; then
  exec unshare --mount --cgroup --propagation private "$0" --inside-private-namespace "$@"
fi
shift
export SHARING_CGROUP_DIRECTORY
SHARING_CGROUP_DIRECTORY=$(mktemp -d /tmp/sharing-cgroup.XXXXXX)
mount -t cgroup2 -o ro cgroup2 "$SHARING_CGROUP_DIRECTORY"
exec "$@"
