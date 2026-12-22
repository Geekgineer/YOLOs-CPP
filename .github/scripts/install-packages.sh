#!/bin/bash
# Install apt packages on a CI runner, retrying when a package mirror stalls.
# Downloads run separately from the install, so a timeout never interrupts dpkg.
# Finished downloads are kept between attempts.
# usage: install-packages.sh <package>...
set -euo pipefail

APT=(apt-get -y -o Acquire::Retries=3 -o Acquire::http::Timeout=20 -o Acquire::https::Timeout=20)

# GitHub runners list several mirrors here, with Azure's first. apt only moves on
# when a mirror is down, not when it is slow, so remove Azure's before retrying.
MIRRORS="${APT_MIRRORS_FILE:-/etc/apt/apt-mirrors.txt}"

drop_azure_mirror() {
    if grep -qs 'azure\.archive' "$MIRRORS" && grep -v 'azure\.archive' "$MIRRORS" | grep -q '^http'; then
        echo "Switching away from the Azure package mirror" >&2
        sudo sed -i.bak '/azure\.archive/d' "$MIRRORS"
    fi
}

# retry <first limit> <later limit> <command>...
retry() {
    local limit=$1 later=$2 attempt
    shift 2
    for attempt in 1 2 3; do
        if sudo timeout --kill-after=10 "$limit" "$@"; then
            return 0
        fi
        echo "Attempt $attempt of 3 failed: $*" >&2
        drop_azure_mirror
        limit=$later
        sleep 5
    done
    return 1
}

retry 60 90 "${APT[@]}" update
retry 90 240 "${APT[@]}" install --download-only "$@"
sudo "${APT[@]}" install "$@"
