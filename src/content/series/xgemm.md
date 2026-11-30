---
title: xGeMM
tagline: Writing single-precision matrix multiplication from scratch in CUDA, one optimisation at a time, until it gets close to cuBLAS.
order: 1
kind: sequence
repo: https://github.com/tgautam03/xGeMM
art: gemm
---

Matrix multiplication sits at the heart of almost every neural network, and NVIDIA’s cuBLAS does it extremely fast. It starts from a naive CUDA kernel and closes the gap step by step: global memory coalescing, shared memory tiling, 1D and 2D thread coarsening with registers, and vectorised memory access. Each chapter explains the hardware idea first, then the code, then the benchmark.
