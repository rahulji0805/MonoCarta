#!/usr/bin/env bash
# Download TUM RGB-D sequences into data/ (git-ignored).
# Usage: scripts/download_tum.sh fr1_xyz [fr1_desk ...]
set -euo pipefail

base_url="https://cvg.cit.tum.de/rgbd/dataset"
data_dir="$(cd "$(dirname "$0")/.." && pwd)/data"

if [ $# -eq 0 ]; then
    echo "usage: $0 fr1_xyz|fr1_desk|fr2_xyz|fr2_desk|fr3_long_office_household ..." >&2
    exit 1
fi

mkdir -p "$data_dir"
for short_name in "$@"; do
    case "$short_name" in
        fr[123]_*) ;;
        *) echo "unknown sequence: $short_name" >&2; exit 1 ;;
    esac
    camera="freiburg${short_name:2:1}"
    full_name="rgbd_dataset_${camera}_${short_name:4}"
    if [ -d "$data_dir/$full_name" ]; then
        echo "$full_name already present"
        continue
    fi
    archive="$data_dir/$full_name.tgz"
    # The server often stalls or resets. We loop instead of using curl --retry,
    # because --retry discards what the failed attempt downloaded.
    # -C - resumes a partial file; -f stops an error page being saved as data.
    attempt=1
    until curl -fsSL -C - --connect-timeout 20 --speed-limit 10000 --speed-time 15 \
        -o "$archive" "$base_url/$camera/$full_name.tgz"; do
        if [ "$attempt" -ge 20 ]; then
            echo "giving up on $full_name; run again to resume" >&2
            exit 1
        fi
        attempt=$((attempt + 1))
        echo "connection lost, resuming (attempt $attempt)" >&2
        sleep 2
    done
    # Extract aside, then rename, so an interrupted run never looks complete.
    extract_dir="$(mktemp -d "$data_dir/.extract.XXXXXX")"
    tar -xzf "$archive" -C "$extract_dir" --no-same-owner
    mv "$extract_dir/$full_name" "$data_dir/$full_name"
    rmdir "$extract_dir"
    rm "$archive"
done
