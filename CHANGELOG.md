# Changelog

## 0.2.0

- Embed Stockcrab with `analysis::Analyzer`. Pass an explicit NNUE path and
  get typed moves, scores, and statistics from a blocking search.
- Enable `serde` to serialize search updates and scores, or `fetch-net` to
  download and verify the pinned NNUE directly from Stockfish.
- Use fallible engine setup and search APIs, and checked board queries that
  report missing squares. Failed option changes preserve the previous settings.
- Sync search and evaluation performance changes through Stockfish
  `cc5e425c`. The pinned network is `nn-684d0e60e71d.nnue`, and the default
  single-thread bench matches C++ at 1,537,832 nodes.
- Run focused Criterion benchmarks for perft and analyzer startup.

## 0.1.0

First crates.io release.
