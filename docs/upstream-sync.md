# Upstream sync

The canonical Stockfish revision, network filename, full network checksum, and
bench node count are pinned together in [`config/upstream.env`](../config/upstream.env).
The network comes from [Stockfish's network host](https://tests.stockfishchess.org/api/nn/nn-f12a5c2e781c.nnue)
through `scripts/fetch-net.sh`.

## 2026-12-21 — `a7af0dc9` to `10aa82cd`

The network stays at `nn-f12a5c2e781c.nnue`. The depth-13 bench at Hash 16 and
Threads 1 matches C++ at 2,253,975 nodes and all 639 normalized search records.

| Upstream commit | Rust treatment |
|---|---|
| `7e90d708` | Track an `Engine::dirty` flag to skip redundant TT/history clears on startup, `search_clear`, and unchanged `Hash`/`Threads` options; clear workers in `Worker::new` instead of re-clearing in `ThreadPool::try_set`; add `TranspositionTable::size` and make `Engine::wait_for_search_finished` take `&self`. |
| `d3d96775` | Search all winning (or all losing) root moves together when `rootInTB`, and promote the best `tb_rank` move unless the best move has an exact mate score (`same_tb_group`, `promote_best_tb_move`). |
| `1dcf318b` | No change: Rust's `Network` is a small handle whose feature transformer is parsed directly into shared huge-page memory on Unix (`load_into_shared`). |
| `b1663e8c` | C++ Makefile WebAssembly/macOS fix; no Rust counterpart. |
| `6b78dea3` | Compute the per-chunk `valid` mask from `index < n` in `quiet_router::route_quiets`. |
| `3ce968fa` | Fold move-ordering piece value multipliers at compile time, add a two-move fast path and skip partitioning when `limit == i32::MIN` in `partial_insertion_sort`, use AVX2 `movemask` + `popcnt` in `ranking_move_sorter`, simplify AVX2 `SqrClippedReLU::propagate_pair` with `sra` + `max_epi8`, make `Network::layer_stack` branchless, flatten `NetworkArchitecture::propagate_layers` stack buffers, simplify `Position::compute_threats`, replace `lmr_divisor` with `lmr_history` reciprocal multiplication, use unsigned `reduction_scale`, and read TT `depth8` before loading the remaining entry fields. (The GCC-only inline `asm` barrier in `AffineTransformSparseInput` does not apply to LLVM.) |
| `83a8f8c6` | No change: `src/zobrist.rs` already omits redundant 64-bit masks. |
| `10aa82cd` | Simplify `geometry::find_closest` to `occupied & !(o - 0x0303_0303_0303_0303)`. (The C++ Makefile `-funroll-loops` tweak does not apply to Rust.) |

## 2026-12-20 — `feb944e2` to `a7af0dc9`

The depth-13 bench at Hash 16 and Threads 1 matches C++ at 2,253,975 nodes and
all 639 normalized search records. Random standard and Chess960 positions and
the 3-4-5 piece tablebase comparisons, with `Syzygy50MoveRule` on and off, also
match. Evaluation, search, and Syzygy expectations were regenerated from C++.
`AUTHORS` now also lists the two contributors added by `81c86513` and `d1579d70`.

| Upstream commit | Rust treatment |
|---|---|
| `88fe5abc` | Rank up to 32 qualifying moves at once in the partial insertion sort when the AVX-512 sorter is unavailable. |
| `2c245709` | C++ correction history alias cleanup; the Rust tables already have these names. |
| `fb49a3cb` | Comments on the sparse layer's split accumulators. |
| `288f52c7` | No change: the Rust history prefetches already run after the move, with the child's side to move. |
| `bd7666cf` and `99b07a08` | Seek a mate when the root is a decisive tablebase position. |
| `5266764b` and `990f6b28` | `export_net` writes only an embedded network, so the network writers and the unused network description are removed. |
| `702af649` | Index Syzygy table buckets without the lowest key bit, and check at compile time that every material key fits. |
| `71f1a50c` | Apply the packus and widening weight permutations as one order at load. |
| `dfdff79e` | Pin `nn-f12a5c2e781c.nnue` and its full SHA-256. |
| `db13f963` | Use a zero static evaluation difference unless both evaluations are known. |
| `4c7d9f26` | C++ style cleanup. |
| `1fc0bfe2` | Read the TT move and value without a hit check (a miss leaves them empty) and simplify the PV flags. |
| `84eda064` | Keep `PP_3Wide::make_index` only as a test reference. |
| `666af41f` | Skip the MultiPV tablebase ordering after a stopped search. |
| `217b9466` and `5ba75d65` | C++ shared memory cleanups with no Rust counterpart. |
| `e3eb4662` | C++ build targets; no change. |
| `42688830` | Reject `NumaPolicy` CPU indices that do not exist on the system. |
| `7021e3fc` | Remove the followPV condition from internal iterative reductions. |
| `a5b0d449` | Compute the original time adjustment from milliseconds in nodes-as-time mode. |
| `5898814f` | End the Syzygy PV extension without DTZ ranking, and check repetitions rather than draws when `Syzygy50MoveRule` is off. |
| `58531ebd` | Collapse the shared network memory into huge pages before writing it. |
| `c1dc534f` | Declare the per-move search variables inside the move loops. |
| `e0d8682a` | Split out the tablebase probe helpers, the aspiration window loop, and the root move updates. |
| `84420a41` | Route quiet moves with a displacement map on AVX-512 ICL builds. |
| `fc004657` | Clamp the squared ReLU input to 16 bits. The other kernels are for targets without SSE2 or NEON, which Stockcrab does not build for. |
| `4931c71d` | Share the fail-high handling of search and qsearch, and store the qsearch stand-pat entry without a bound. |
| `fe7fd5b1` | Compute threat updates in ray space on AVX-512 ICL builds, in the new `geometry` module. |
| `a7af0dc9` | Read the affine layer weights in bulk. |
| `22586d22`, `64e2b0ce` and `97824b17` | C++ UCI test harness changes. |
| `69777bf7`, `08e3ce59`, `a44bf268`, `e48c7040`, `a8d7774c`, `80c02495`, `24e2040f`, `ccb6fc89` and `c256bd08` | C++ CI changes. |

## 2026-12-12 — `96b1f64e` to `feb944e2`

The depth-13 bench at Hash 16 and Threads 1 matches C++ at 2,429,098 nodes and
all 639 normalized search records. Random standard and Chess960 positions and
the 3-4-5 piece tablebase comparisons also match. Evaluation, search, and Syzygy
expectations were regenerated from C++.

| Upstream commit | Rust treatment |
|---|---|
| `ee889173` | Show a mated-in Skill Level pick as a bound, falling back on its previous score and PV if it was not searched. |
| `28dd41c6` | C++ forward declaration cleanup. |
| `15ee71a5` and `feb944e2` | A null move condition removed and then restored; no change. |
| `c21ee1e9` | Remove `OUTPUT_SCALE`. |
| `a810b925` | Add an SSE2 accumulator kernel, used on CPUs without AVX2. The previous scalar loops were not vectorized. |
| `12e80770` | Remove the fail-high recovery depth reduction. |
| `86b3f208` | C++ link flag change. |
| `4b89b17c` | Remove the root depth condition on extending at the root. |
| `d1579d70` | Use the hybrid accumulator update for block changes and more king moves. |
| `4c3a14e8` | Order MultiPV tablebase lines by mate score once the search has proven one. |
| `a37ad9c8` | Compute the capture history key once, before the move. `Stack` keeps the indices rather than a pointer. |
| `a0eb0b75` | Pin `nn-6abd563d6cfa.nnue` and its full SHA-256. |
| `298f83a9` | C++ CI workflow removal. |
| `7924889c` | Start each root move's previous PV with the move itself. |
| `8ba621c8` | Wait for `stop` or `ponderhit` when there are no legal moves. |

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
