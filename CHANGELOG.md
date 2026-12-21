# Changelog

## Unreleased

- Sync search, evaluation, move ordering, and Syzygy root TB handling through
  Stockfish `10aa82cd` (`0.3.0+sf.dev-20261220-10aa82cd`). The pinned network
  remains `nn-f12a5c2e781c.nnue` and the default single-thread bench matches
  C++ at 2,253,975 nodes.
- Convert bitboard attack and geometry tables to compile-time `const fn`
  statics, removing runtime initialization checks on hot attack paths.
- Harden internal Rust safety and eliminate raw-pointer boilerplate across
  `MovePicker`, `Position`'s `StateInfo` ring, `Search` `Stack` (`StackCursor`
  / `StackRef`), `Syzygy` `PairsData`, `TranspositionTable`, `history`, and
  `nnue::network`.

## 0.3.0

- The version's build metadata names the Stockfish base, so this release is
  `0.3.0+sf.dev-20261219-a7af0dc9`. The engine reports it in its name.
- Sync search and evaluation through Stockfish `a7af0dc9`. The pinned network
  is `nn-f12a5c2e781c.nnue`, and the default single-thread bench matches C++
  at 2,253,975 nodes.
- Faster NNUE evaluation and move ordering, as in Stockfish: SSE2 dense layers
  and a non-zero input bitset on x86-64, ray-space threat updates and quiet
  move routing on AVX-512 ICL CPUs, and faster move sorting without AVX-512.
- `export_net` writes only an embedded network. Stockcrab embeds none, so it
  now reports that there is nothing to export, and the network writers are
  removed from the low-level API.
- `NumaPolicy` rejects CPU indices that do not exist on the system.
- `fetch-net` now uses the `aws-lc-rs` TLS backend, which compiles C code.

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
