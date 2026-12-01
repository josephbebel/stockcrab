# Upstream sync

The canonical Stockfish revision, network filename, full network checksum, and
bench node count are pinned together in [`config/upstream.env`](../config/upstream.env).
The network comes from [Stockfish's network host](https://tests.stockfishchess.org/api/nn/nn-cffaa7088d7d.nnue)
through `scripts/fetch-net.sh`.

## 2026-12-01 — `cc5e425c` to `96b1f64e`

The depth-13 bench at Hash 16 and Threads 1 matches C++ at 1,473,344 nodes.
Evaluation, search, and Syzygy expectations were regenerated from C++.

| Upstream commit | Rust treatment |
|---|---|
| `14708a2b` | Check the previous move's search statistics before extracting its destination for the continuation penalty. |
| `39a2bc72` | Skip late move reduction adjustments at depth one outside PV nodes. |
| `6808f781` | Pin `nn-cffaa7088d7d.nnue` and its full SHA-256. |
| `96b1f64e` | Adjust the null move pruning threshold and reduce depth after a narrow fail-low. |

## 2026-11-30 — `6d8ba951` to `cc5e425c`

The network stays at `nn-684d0e60e71d.nnue`. The depth-13 bench at Hash 16 and
Threads 1 matches C++ at 1,537,832 nodes. The search and Syzygy test
expectations were regenerated using the pinned C++ build.

| Upstream commit | Rust treatment |
|---|---|
| `eb0403f1` | Separate capture history by whether the destination square is attacked. |
| `acfa0bb7` | Use the same threshold for every move in the scalar and AVX-512 sorters. |
| `cc5e425c` | Increase history update depth when the best value meets or exceeds static evaluation. |

## 2026-11-29 — `88337401` to `6d8ba951`

The network stays at `nn-684d0e60e71d.nnue`. The depth-13 bench at Hash 16 and
Threads 1 matches C++ at 1,664,096 nodes and all 639 normalized search
records on both the native and baseline SSE2 builds. Perft, position state,
and static evaluation also match. Thirty standard and thirty Chess960
differential positions matched at depth 8.

| Upstream commit | Rust treatment |
|---|---|
| `2e01e79` and `e24209a` | C++ build scratch file cleanup. Cargo already keeps its outputs in the target directory. |
| `1af972e` | Pack baseline SSE2 weights in input pairs and skip pairs of zero activations. |
| `5bdfd3e` | Exclude missing TT values from the PV node reduction term. |
| `7a41728` | Update search and history tuning, and rederive the search expectations from C++. |
| `8f523c5` and `480f76f` | Remove an unreachable en passant evasion branch and reuse the pawn push helper. |
| `ef09b98` | Search root PV moves at depth at least one from the second iteration onward. |
| `6d8ba95` | Pack the sliding attack masks into one 32-byte entry per square and reuse the diagonal masks. |

## 2026-11-27 — `3e8fde75` to `88337401`

The port includes the search and position changes through `54845c3e` and the
five subsequent commits. The depth-13 bench at Hash 16 and Threads 1 matches
C++ at 1,128,273 nodes and all 639 normalized search records. Perft, position
state, and static evaluation also match. Thirty standard and thirty Chess960
differential positions matched at depth 8.

| Upstream commit | Rust treatment |
|---|---|
| `d911805c` | The C++ compile-time attack-table refactor has no corresponding search change in the Rust table representation. |
| `81c86513` | C++ comment and include cleanup. |
| `d0401bd0` | Cache the bounded repetition lookback window. |
| `65a6fa73` | Remove unused null-stack branches in worker move handling. |
| `29f9cb7b` | C++ Makefile rebuild tracking. Cargo tracks Rust build inputs. |
| `54845c3e` | Allow quiescence futility pruning for promotions. |
| `8d4320f3` | Simplify FEN castling-right parsing and preserve the original invalid token in errors. |
| `7f531dcd` | Split pawn correction history by whether any queen remains. |
| `6ae0e8fb` | C++ custom allocator change. Rust's typed allocations manage array lengths and destruction. |
| `d60859c3` | Pin `nn-684d0e60e71d.nnue` and its full SHA-256. |
| `88337401` | Remove the evaluation correlation term. |
