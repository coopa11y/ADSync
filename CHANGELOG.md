# Changelog

This changelog covers the HearAlong downstream branch only. The fork's main
branch tracks upstream ADSync.

## 0.1.0+hearalong.1 - 2026-11-27

Based on [upstream ADSync 0.1.0, commit 9377e0b](https://github.com/JohnnyTheCoder1/ADSync/commit/9377e0b328888d9880a444469b7e15a6e1d742af).

- Extracts basic spectral features in overlapping FFT blocks while preserving
  whole-track normalization and onset detection.
- Bounds high-pass filter and RMS-normalization workspace for long tracks,
  without changing the short-track or silence-trim behavior.
- Fixes offset and drift anchor scoring in the accuracy harness. This does not
  change alignment or rendering.
- Adds generated regression coverage for all three changes.
