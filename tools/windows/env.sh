# WINPORT: sourced by tools/windows/msys.sh inside RubyInstaller's MSYS2 UCRT64 shell.
# RubyInstaller places MSYS2 at <ruby>/msys64, so Ruby's bin is one level up.
export PATH="$(cygpath -u "$(cygpath -m /)/../bin"):/ucrt64/bin:/usr/bin:$PATH"
export JOBS=${JOBS:-4} CC=gcc CXX=g++
