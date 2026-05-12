# ICML Code Repository

This repository contains two main Python files for optimization and reinforcement learning research:

## Files Overview

### 1. adamo.py - AdamO Optimizer

A PyTorch implementation of AdamO (Adam with Orthogonality correction), which extends the standard Adam optimizer with orthogonality constraints for matrix-like parameters. It provides both a functional API and an optimizer class with orthogonality correction using scale-only budget projection.

### 2. td3bc.py - TD3+BC with Spectral Analysis

An enhanced implementation of TD3+BC from the official offlinerl-kit codebase, extended with spectral analysis diagnostics for studying the Hurwitz matrix properties of the S matrix. This helps analyze learning stability in offline reinforcement learning.
