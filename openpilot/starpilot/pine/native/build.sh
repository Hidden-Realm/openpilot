#!/usr/bin/env bash
# Builds the library for the comma on any computer with an ARM compiler: CC=aarch64-linux-gnu-gcc ./build.sh
# It uses nothing from outside, so it runs on every version of the comma's system.
set -e
cd "$(dirname "$0")"
OUT=${1:-libpine_draw.so}
${CC:-aarch64-linux-gnu-gcc} -O2 -std=c11 -Wall -Werror -shared -fPIC -ffreestanding -nostdlib -fno-stack-protector -fno-tree-loop-distribute-patterns \
  -Wl,-z,max-page-size=4096 -Wl,--build-id=none -Wl,-soname,libpine_draw.so -s -o "$OUT" draw.c
