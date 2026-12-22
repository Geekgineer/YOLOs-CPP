#!/bin/bash
# Install apt packages on a CI runner, retrying when a package mirror stalls.
# Downloads run separately from the install, so a timeout never interrupts dpkg.
# usage: install-packages.sh <package>...
set -euo pipefail

APT=(apt-get -y -o Acquire::Retries=3 -o Acquire::http::Timeout=20 -o Acquire::https::Timeout=20)

retry() {
    local limit=$1 attempt
    shift
    for attempt in 1 2 3; do
        if sudo timeout --kill-after=10 "$limit" "$@"; then
            return 0
        fi
        echo "Attempt $attempt of 3 failed: $*" >&2
        sleep 5
    done
    return 1
}

retry 90 "${APT[@]}" update
retry 240 "${APT[@]}" install --download-only "$@"
sudo "${APT[@]}" install "$@"
