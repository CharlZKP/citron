#!/bin/sh
# WINPORT: run a command inside RubyInstaller's MSYS2 UCRT64 environment.
# RUBY_ROOT selects the Ruby installation (default C:/Ruby34-x64).
# Example: tools/windows/msys.sh 'rake'
RUBY_ROOT=${RUBY_ROOT:-/c/Ruby34-x64}
root=$(cd "$(dirname "$0")/../.." && pwd)
exec env MSYSTEM=UCRT64 CHERE_INVOKING=1 \
  "$RUBY_ROOT/msys64/usr/bin/bash.exe" -lc "cd '$root' && . tools/windows/env.sh && $*"
