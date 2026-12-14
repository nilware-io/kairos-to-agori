#!/bin/bash
# Mirror canvas/native to a Mac build host (the source of truth stays in this repo), into ~/kairos-native.
#   KAIROS_MAC=<ssh host> ./sync.sh
# Build products, tmp/, Package.resolved and the app's bundled resources (App/bundle/ui, coreml) on the
# Mac are left alone.
set -euo pipefail
HOST=${KAIROS_MAC:?set KAIROS_MAC=<ssh host of the Mac>}
HERE=$(cd "$(dirname "$0")" && pwd)
rsync -a --delete --exclude .build --exclude build --exclude tmp --exclude Package.resolved \
  --exclude 'App/bundle/ui' --exclude 'App/bundle/coreml' --exclude project.xcworkspace --exclude xcuserdata --exclude '*.xcuserstate' \
  "$HERE/" "$HOST:kairos-native/"
