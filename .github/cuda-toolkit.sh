#!/bin/sh
# Unpacks what compiles the GPU kernel into the folder $1: nvcc 12.0 and its headers, from NVIDIA's conda channel.
# A driver refuses kernels from a toolkit that is newer than itself, so a newer one would shut out users.
set -eu

fetch() {
    curl -fsSL --retry 5 -o "$1/$2" "https://conda.anaconda.org/nvidia/linux-64/$2"
    echo "$3  $1/$2" | sha256sum -c -
    tar -xjf "$1/$2" -C "$1"
    rm "$1/$2"
}

mkdir -p "$1"
fetch "$1" cuda-nvcc-12.0.140-0.tar.bz2 6719b433b15a64c188a5539793f649169213f4b34756c99d37df5f1d38b1c2da
fetch "$1" cuda-cudart-dev-12.0.146-0.tar.bz2 ac0b769c4832cb4fdd7a34aba4cef3b75a465b12b6cdc686460c2f10e0132232
