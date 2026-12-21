// Stockcrab, a Rust port of Stockfish, a UCI chess playing engine derived from Glaurung 2.1
// Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)
//
// Stockcrab is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// Stockcrab is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.

//! Move picker module - Rust port of Stockfish's movepick.h/movepick.cpp
//!
//! The MovePicker class is used to pick one legal move at a time from the
//! current position. The most important method is next_move(), which emits one
//! new legal move on every call, until there are no moves left.
//! MovePicker attempts to return the moves which are most likely to get a cut-off first.

use crate::bitboard_fast::square_bb_pub;
use crate::history::*;
use crate::movegen::{
    ExtMove, MOVE_LIST_CAPACITY, MoveList, generate_captures_unchecked,
    generate_evasions_unchecked, generate_quiets_unchecked,
};
use crate::position::Position;
use crate::types::*;

/// Fold the move-ordering weights into the lookup tables at compile time.
const fn scaled_piece_value<const SCALE: i32>() -> [i32; PIECE_NB] {
    let mut values = [0; PIECE_NB];
    let mut i = 0;
    while i < PIECE_NB {
        values[i] = SCALE * PIECE_VALUE[i];
        i += 1;
    }
    values
}

const SCALED_PIECE_VALUE_7: [i32; PIECE_NB] = scaled_piece_value::<7>();
const SCALED_PIECE_VALUE_20: [i32; PIECE_NB] = scaled_piece_value::<20>();

// This is the Rust equivalent of Stockfish's USE_AVX512 MoveSorter.  The
// compile-time feature check keeps the portable build free of AVX-512 code;
// native builds on supported x86-64 CPUs use the same 16-entry register
// sorter as the C++ implementation.  `_kadd_mask16` requires AVX512DQ, so the
// sorter is gated on both avx512f and avx512dq.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512dq"
))]
// The helpers below are `unsafe fn`s made entirely of AVX-512 intrinsics.
#[allow(unsafe_op_in_unsafe_fn)]
mod avx512_move_sorter {
    use super::ExtMove;
    use core::arch::x86_64::*;

    // Lane packing requires an 8-byte ExtMove with `mv` in the low dword and `value` in the high
    // dword.
    const _: () = assert!(core::mem::size_of::<ExtMove>() == 8);
    const _: () = assert!(core::mem::offset_of!(ExtMove, mv) == 0);
    const _: () = assert!(core::mem::offset_of!(ExtMove, value) == 4);

    pub struct MoveSorter {
        sorted_values: __m512i,
        sorted_moves: __m512i,
    }

    impl MoveSorter {
        pub const MAX_ELEMENTS: usize = 16;

        #[inline(always)]
        pub unsafe fn new() -> Self {
            Self {
                sorted_values: _mm512_set1_epi32(i32::MIN),
                sorted_moves: _mm512_setzero_si512(),
            }
        }

        /// C++ `MoveSorter{values, moves}`: a sorter holding already sorted lanes.
        #[cfg(all(
            target_feature = "avx512bw",
            target_feature = "avx512vbmi",
            target_feature = "avx512vbmi2"
        ))]
        #[inline(always)]
        pub unsafe fn from_parts(sorted_values: __m512i, sorted_moves: __m512i) -> Self {
            Self {
                sorted_values,
                sorted_moves,
            }
        }

        #[inline(always)]
        pub unsafe fn insert(&mut self, m: ExtMove) {
            debug_assert_ne!(m.value, i32::MIN);
            let move_value = _mm512_set1_epi32(m.mv.raw() as i32);
            let value = _mm512_set1_epi32(m.value);
            let below = _mm512_cmplt_epi32_mask(self.sorted_values, value);
            let predecessors = _mm512_alignr_epi32::<15>(self.sorted_values, value);
            self.sorted_values =
                _mm512_mask_min_epi32(self.sorted_values, below, value, predecessors);
            let expand = _kadd_mask16(below, !0u16);
            self.sorted_moves = _mm512_mask_expand_epi32(move_value, expand, self.sorted_moves);
        }

        #[inline(always)]
        unsafe fn write_one(
            &self,
            moves: *mut ExtMove,
            offset: usize,
            count: usize,
            indices: __m512i,
        ) {
            let store_count = count.saturating_sub(offset).min(8);
            if store_count != 0 {
                let ext_moves =
                    _mm512_permutex2var_epi32(self.sorted_moves, indices, self.sorted_values);
                let mask = ((1u16 << store_count) - 1) as __mmask8;
                _mm512_mask_storeu_epi64(moves.add(offset) as *mut i64, mask, ext_moves);
            }
        }

        #[inline(always)]
        pub unsafe fn write_sorted(&self, moves: *mut ExtMove, count: usize) {
            debug_assert!(count <= Self::MAX_ELEMENTS);
            self.write_one(
                moves,
                0,
                count,
                _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23),
            );
            self.write_one(
                moves,
                8,
                count,
                _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31),
            );
        }
    }
}

// C++ `USE_AVX512ICL` quiet routing: VBMI (`vpermb`) and VBMI2 (`vpexpandb`), plus the
// AVX-512 sorter above for the final writes.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512dq",
    target_feature = "avx512vbmi",
    target_feature = "avx512vbmi2"
))]
#[allow(unsafe_op_in_unsafe_fn)]
mod quiet_router {
    use super::ExtMove;
    use super::avx512_move_sorter::MoveSorter;
    use core::arch::x86_64::*;

    //           Original scored ExtMove array
    //                         |
    //               Load and deinterleave
    //                         |
    //          +--------------+--------------+
    //          |                             |
    //   Original moves                Original scores
    //          |                             |
    //          |                   Compare against limit
    //          |                             |
    //          |                 +-----------+-----------+
    //          |                 |                       |
    //          |           Selection mask           Encode keys
    //          |                 |                 64 * score - i
    //          |                 |                       |
    //          |           Expand indices          Compress keys
    //          |                 |                       |
    //          |           Six parallel            Bitonic sort
    //          |           compositions             and merges
    //          |                 |                       |
    //          |           Suffix indices          Prefix indices
    //          |                 |                       |
    //          |                 +-----------+-----------+
    //          |                             |
    //          |                    Final permutation
    //          |                             |
    //          +----------------+------------+
    //                           |
    //               Permute moves and scores
    //                           |
    //                  Reinterleave records
    //                           |
    //                 Original array updated

    /// `_MM_PERM_CDAB`: swap neighbouring elements (or 128-bit lanes).
    const CDAB: i32 = 0xB1;
    /// `_MM_PERM_BADC`: swap neighbouring pairs of elements (or 128-bit lanes).
    const BADC: i32 = 0x4E;

    /// Lanes that keep the larger key in a merge step of the bitonic network.
    const fn maxima(length: usize, step: usize) -> u16 {
        let mut mask = 0u16;
        let mut i = 0;
        while i < 16 {
            if (i & length != 0) == (i & step != 0) {
                mask |= 1 << i;
            }
            i += 1;
        }
        mask
    }

    /// One step of C++ `merge_quiet_keys<Length, Step>`; `SHUFFLE` pairs each lane with the one
    /// `STEP` away.
    #[inline(always)]
    unsafe fn merge_step<const STEP: usize, const SHUFFLE: i32>(
        x: __m512i,
        length: usize,
    ) -> __m512i {
        let y = if STEP < 4 {
            _mm512_shuffle_epi32::<SHUFFLE>(x)
        } else {
            _mm512_shuffle_i32x4::<SHUFFLE>(x, x)
        };
        _mm512_mask_max_epi32(_mm512_min_epi32(x, y), maxima(length, STEP), x, y)
    }

    /// C++ `merge_quiet_keys<Length>`: the steps `Length / 2, ..., 1`.
    #[inline(always)]
    unsafe fn merge_quiet_keys<const LENGTH: usize>(mut x: __m512i) -> __m512i {
        if LENGTH > 8 {
            x = merge_step::<8, BADC>(x, LENGTH);
        }
        if LENGTH > 4 {
            x = merge_step::<4, CDAB>(x, LENGTH);
        }
        if LENGTH > 2 {
            x = merge_step::<2, BADC>(x, LENGTH);
        }
        merge_step::<1, CDAB>(x, LENGTH)
    }

    /// C++ bitboard.h `AllSquares`: the bytes 0..63.
    #[inline(always)]
    unsafe fn all_squares() -> __m512i {
        static BYTES: [u8; 64] = {
            let mut a = [0u8; 64];
            let mut i = 0;
            while i < 64 {
                a[i] = i as u8;
                i += 1;
            }
            a
        };
        _mm512_loadu_si512(BYTES.as_ptr().cast())
    }

    /// C++ `route_quiets`: move the entries of `dst[..n]` scoring at least `limit` to the front,
    /// sorted by descending score (stable), and the others behind them, exactly where the
    /// scalar partial insertion sort leaves them.
    ///
    /// # Safety
    ///
    /// `dst[..n]` are initialized ExtMoves and `1 < n <= 64`.
    #[inline(always)]
    pub unsafe fn route_quiets(dst: *mut ExtMove, n: usize, limit: i32) {
        const _: () = assert!(core::mem::size_of::<ExtMove>() == 8);
        debug_assert!(1 < n && n <= 64);

        let mut scores = [_mm512_setzero_si512(); 4];
        let mut moves = [_mm512_setzero_si512(); 4];
        let mut keys = [0i32; 64 + 16];
        let mut selected = 0u64;
        let mut count = 0usize;

        let all = all_squares();
        let lanes = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(all));
        let odd = _mm512_slli_epi32::<1>(lanes);
        let even = _mm512_add_epi32(odd, _mm512_set1_epi32(1));

        for i in (0..n).step_by(16) {
            // The masked loads touch only `dst[i..n]`. Each record's move dword includes the
            // padding after `mv`; it is carried along and stored back into the same padding.
            let index = _mm512_add_epi32(lanes, _mm512_set1_epi32(i as i32));
            let valid = _mm512_cmplt_epi32_mask(index, _mm512_set1_epi32(n as i32));
            let lo = _mm512_maskz_loadu_epi64(valid as __mmask8, dst.add(i).cast());
            let hi =
                _mm512_maskz_loadu_epi64((valid >> 8) as __mmask8, dst.add((i + 8).min(n)).cast());
            moves[i / 16] = _mm512_permutex2var_epi32(lo, odd, hi);
            let v = _mm512_permutex2var_epi32(lo, even, hi);
            let keep = _mm512_mask_cmpge_epi32_mask(valid, v, _mm512_set1_epi32(limit));
            scores[i / 16] = v;
            selected |= u64::from(keep) << i;

            // The maximum possible quiet move score is 624000 thus every key fits
            // in the 32-bit range (64 * 624000 + 63 ~= 40M).
            let key = _mm512_sub_epi32(_mm512_slli_epi32::<6>(v), index);
            // count <= i, so the 16 stored lanes stay within `keys`.
            _mm512_storeu_si512(
                keys.as_mut_ptr().add(count).cast(),
                _mm512_maskz_compress_epi32(keep, key),
            );
            count += keep.count_ones() as usize;
        }
        _mm512_storeu_si512(
            keys.as_mut_ptr().add(count).cast(),
            _mm512_set1_epi32(i32::MIN),
        );

        // Suffix: Compute destinations of the moves that have a score below limit
        let mut source = _mm512_mask_expand_epi8(all, selected, all);
        for _ in 0..6 {
            source = _mm512_permutexvar_epi8(source, source);
        }

        let unused = _mm512_set1_epi32(i32::MIN);
        let reverse = _mm512_sub_epi32(_mm512_set1_epi32(15), lanes);
        let mut sorted = [unused; 4];

        // Prefix: Sort the keys with a bitonic network
        for i in (0..count).step_by(16) {
            let mut first = merge_quiet_keys::<16>(merge_quiet_keys::<8>(merge_quiet_keys::<4>(
                merge_quiet_keys::<2>(_mm512_loadu_si512(keys.as_ptr().add(i).cast())),
            )));

            for j in (1..=i / 16).rev() {
                let last = _mm512_permutexvar_epi32(reverse, first);
                let prev = sorted[j - 1];
                sorted[j] = merge_quiet_keys::<16>(_mm512_min_epi32(prev, last));
                first = merge_quiet_keys::<16>(_mm512_max_epi32(prev, last));
            }
            sorted[0] = first;
        }

        // Combine the prefix and suffix
        for i in (0..n).step_by(16) {
            let suffix = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(source));
            source = _mm512_shuffle_i32x4::<0b00_11_10_01>(source, source);
            let prefix = sorted[i / 16];
            let slots = _mm512_mask_sub_epi32(
                suffix,
                _mm512_cmpgt_epi32_mask(prefix, unused),
                _mm512_setzero_si512(),
                prefix,
            );

            let gather = |table: &[__m512i; 4]| {
                let mut result = _mm512_permutex2var_epi32(table[0], slots, table[1]);
                if n > 32 {
                    let high = _mm512_permutex2var_epi32(table[2], slots, table[3]);
                    result = _mm512_mask_mov_epi32(
                        result,
                        _mm512_test_epi32_mask(slots, _mm512_set1_epi32(32)),
                        high,
                    );
                }
                result
            };

            MoveSorter::from_parts(gather(&scores), gather(&moves))
                .write_sorted(dst.add(i), (n - i).min(16));
        }
    }
}

// Builds without the AVX-512 sorter (C++: gcc and clang with SSE2 or NEON) rank the moves at or
// above the limit instead of inserting them one by one. The rank compares are plain fixed-size
// loops, which LLVM turns into vector compares.
#[cfg(all(
    any(target_arch = "x86_64", target_arch = "aarch64"),
    not(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512dq"
    ))
))]
mod ranking_move_sorter {
    use super::ExtMove;
    use core::mem::MaybeUninit;

    pub struct MoveSorter {
        pub values: [i32; Self::MAX_ELEMENTS],
        pub moves: [MaybeUninit<ExtMove>; Self::MAX_ELEMENTS],
    }

    impl MoveSorter {
        pub const MAX_ELEMENTS: usize = 32;

        #[inline(always)]
        pub fn new() -> Self {
            Self {
                values: [i32::MIN; Self::MAX_ELEMENTS],
                moves: [MaybeUninit::uninit(); Self::MAX_ELEMENTS],
            }
        }

        /// Write each of the first `n` moves to the position given by its rank: the number of
        /// moves with a greater value, or an equal one earlier, so ties keep their order.
        ///
        /// # Safety
        ///
        /// `dst` is valid for `n` writes, the first `n` moves are initialised and the values
        /// from `n` to `N` are `i32::MIN`.
        #[inline(always)]
        unsafe fn write_ranked<const N: usize>(&self, dst: *mut ExtMove, n: usize) {
            let vals: &[i32; N] = self.values.first_chunk().expect("N <= MAX_ELEMENTS");
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            {
                use core::arch::x86_64::*;
                const { assert!(N.is_multiple_of(8)) };
                // SAFETY: AVX2 is enabled by the enclosing cfg gate; `vals` has `N` i32s
                // (a multiple of 8). Ranks of the first `n` moves form a permutation of 0..n,
                // as every other value is `i32::MIN`, and `moves[..n]` are initialized.
                unsafe {
                    let mut vecs = [_mm256_setzero_si256(); 4];
                    let mut indices = [_mm256_setzero_si256(); 4];
                    let chunks = N / 8;
                    let base_idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
                    for k in 0..chunks {
                        vecs[k] = _mm256_loadu_si256(vals.as_ptr().add(k * 8).cast());
                        indices[k] = _mm256_add_epi32(base_idx, _mm256_set1_epi32((k * 8) as i32));
                    }
                    for i in 0..n {
                        let v = self.values[i];
                        debug_assert!(v > i32::MIN);
                        let vv = _mm256_set1_epi32(v);
                        let vi = _mm256_set1_epi32(i as i32);
                        let mut rank = 0usize;
                        // Count one sign bit per comparison, including earlier moves tied with v.
                        for k in 0..chunks {
                            let thresh = _mm256_add_epi32(vv, _mm256_cmpgt_epi32(vi, indices[k]));
                            let above = _mm256_cmpgt_epi32(vecs[k], thresh);
                            rank += (_mm256_movemask_ps(_mm256_castsi256_ps(above)) as u32)
                                .count_ones() as usize;
                        }
                        dst.add(rank).write(self.moves[i].assume_init());
                    }
                }
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            for i in 0..n {
                let v = self.values[i];
                debug_assert!(v > i32::MIN);
                let mut rank = 0;
                for (j, &w) in vals.iter().enumerate() {
                    rank += (w > v - (j < i) as i32) as usize;
                }
                // SAFETY: the ranks of the first `n` moves are a permutation of 0..n, as every
                // other value is `i32::MIN`; the moves are initialised (caller's contract).
                unsafe { dst.add(rank).write(self.moves[i].assume_init()) };
            }
        }

        /// # Safety
        ///
        /// `dst` is valid for `count` writes and the first `count` moves are initialised.
        #[inline(always)]
        pub unsafe fn write_sorted(&mut self, dst: *mut ExtMove, count: usize) {
            debug_assert!(count <= Self::MAX_ELEMENTS);

            if count < Self::MAX_ELEMENTS {
                self.values[count] = i32::MIN;
            }

            // SAFETY: forwarded from the caller; the values from `count` on are `i32::MIN`.
            unsafe {
                if count <= 8 {
                    self.write_ranked::<8>(dst, count);
                } else if count <= 16 {
                    self.write_ranked::<16>(dst, count);
                } else {
                    self.write_ranked::<32>(dst, count);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Move generation stages
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(i8)]
// The variants mirror C++ `Stages`, whose INIT_FIRST_STAGE ends in "Stage".
#[allow(clippy::enum_variant_names)]
enum Stage {
    TT,
    InitFirstStage,

    GoodCapture,
    GoodQuiet,
    BadMoves,

    QSearch,

    Evasion,

    Probcut,
}

// ---------------------------------------------------------------------------
// MovePicker - Incrementally generates and orders moves
// ---------------------------------------------------------------------------

/// Borrowed position and history tables passed into [`MovePicker::next_move`].
///
/// Passing these per call instead of storing raw pointers inside `MovePicker` avoids
/// aliasing `Position` and worker-owned history tables across `do_move` and recursive
/// `search` calls, and keeps `MovePicker` 48 bytes smaller per stack frame.
#[derive(Copy, Clone)]
pub struct MovePickerContext<'a> {
    pub pos: &'a Position,
    pub main_history: &'a ButterflyHistory,
    pub low_ply_history: &'a LowPlyHistory,
    pub capture_history: &'a CapturePieceToHistory,
    pub continuation_history: &'a [&'a PieceToHistory],
    pub pawn_history: &'a AtomicPawnHistoryEntry,
}

/// MovePicker incrementally generates and orders moves.
pub struct MovePicker {
    tt_move: Move,
    threshold: i32,
    depth: Depth,
    ply: i32,
    stage: Stage,
    // The kind of picker: GoodCapture (main search), QSearch, Evasion or Probcut.
    first_stage: Stage,
    skip_quiets: bool,

    // Move buffers and pointers
    // PERF: Using MaybeUninit avoids 2KB zero-init per node (matches C++ behavior)
    moves: [core::mem::MaybeUninit<ExtMove>; MOVE_LIST_CAPACITY],
    // Each generate_and_score_* call generates into a stack-local MoveList (as in C++).
    cur: usize,     // Current position in moves array
    end_cur: usize, // End of current stage moves
    end_bad_captures: usize,
    end_bad_moves: usize,
}

impl MovePicker {
    /// Constructor for main search and quiescence search.
    ///
    /// Not inlined, to match the C++ constructor being a separate function.
    #[inline(never)]
    pub fn new_main(pos: &Position, tt_move: Move, depth: Depth, ply: i32) -> Self {
        debug_assert!(
            (0..MAX_PLY).contains(&ply),
            "Ply must be reasonable (0-{}), got {}",
            MAX_PLY - 1,
            ply
        );
        debug_assert!(
            (-10..MAX_PLY).contains(&depth),
            "Depth must be below MAX_PLY, got {}",
            depth
        );

        let first_stage = if pos.checkers() != 0 {
            Stage::Evasion
        } else if depth > 0 {
            Stage::GoodCapture
        } else {
            Stage::QSearch
        };

        let stage = if tt_move != Move::none() && pos.legal(tt_move) {
            Stage::TT
        } else {
            Stage::InitFirstStage
        };

        MovePicker {
            tt_move,
            threshold: 0,
            depth,
            ply,
            stage,
            first_stage,
            skip_quiets: false,
            moves: [const { core::mem::MaybeUninit::uninit() }; MOVE_LIST_CAPACITY],
            cur: 0,
            end_cur: 0,
            end_bad_captures: 0,
            end_bad_moves: 0,
        }
    }

    /// Constructor for ProbCut: generates captures with SEE >= threshold.
    /// NOT inlined to match C++ (MovePicker constructor is a separate function).
    ///
    /// The side to move must not be in check (`pos.checkers() == 0`); this is only
    /// checked by a debug assertion.
    #[inline(never)]
    pub fn new_probcut(pos: &Position, tt_move: Move, threshold: i32) -> Self {
        debug_assert!(
            pos.checkers() == 0,
            "ProbCut MovePicker cannot be created when king is in check (checkers = {:#018x})",
            pos.checkers()
        );

        // Per af181d9f: removed SEE check from TT move condition
        let first_stage = Stage::Probcut;
        let stage = if tt_move != Move::none() && pos.capture_stage(tt_move) && pos.legal(tt_move) {
            Stage::TT
        } else {
            Stage::InitFirstStage
        };

        MovePicker {
            tt_move,
            threshold,
            depth: 0,
            ply: 0,
            stage,
            first_stage,
            skip_quiets: false,
            moves: [const { core::mem::MaybeUninit::uninit() }; MOVE_LIST_CAPACITY],
            cur: 0,
            end_cur: 0,
            end_bad_captures: 0,
            end_bad_moves: 0,
        }
    }

    /// Skip generating quiet moves (used in some search conditions)
    pub fn skip_quiet_moves(&mut self) {
        self.skip_quiets = true;
        if self.stage == Stage::BadMoves || self.stage == Stage::GoodQuiet {
            // discards current-stage and bad quiet moves
            self.end_cur = self.end_bad_captures;
            self.end_bad_moves = self.end_bad_captures;
        }
    }

    // Helper methods for MaybeUninit array access

    /// Write an ExtMove to the moves array at the given index
    ///
    /// # Safety
    ///
    /// `idx < MOVE_LIST_CAPACITY`.
    #[inline(always)]
    unsafe fn set_move(&mut self, idx: usize, em: ExtMove) {
        debug_assert!(idx < MOVE_LIST_CAPACITY);
        // SAFETY: `idx < MOVE_LIST_CAPACITY` by the caller's contract
        unsafe { self.moves.get_unchecked_mut(idx).write(em) };
    }

    /// Read an ExtMove from the moves array at the given index
    /// SAFETY: Caller must ensure idx has been previously written to
    #[inline(always)]
    unsafe fn get_move(&self, idx: usize) -> ExtMove {
        debug_assert!(idx < MOVE_LIST_CAPACITY);
        // SAFETY: idx is bounded by the move count, below MOVE_LIST_CAPACITY, in all callers
        unsafe { self.moves.get_unchecked(idx).assume_init() }
    }

    /// Get the value field of the ExtMove at the given index
    /// SAFETY: Caller must ensure idx has been previously written to
    #[inline(always)]
    unsafe fn get_value(&self, idx: usize) -> i32 {
        debug_assert!(idx < MOVE_LIST_CAPACITY);
        // SAFETY: idx is bounded by the move count, below MOVE_LIST_CAPACITY, in all callers
        unsafe { self.moves.get_unchecked(idx).assume_init_ref().value }
    }

    /// Generate the capture moves and score them for ordering (C++
    /// `generate_and_score<CAPTURES>`); writes from `cur` and returns the end.
    ///
    /// Assigns a numerical value to each move in a list, used for sorting.
    /// Captures are ordered by Most Valuable Victim (MVV), preferring captures
    /// with a good history. Quiet moves are ordered using the history tables.
    #[inline(always)]
    fn generate_and_score_captures(
        &mut self,
        pos: &Position,
        capture_history: &CapturePieceToHistory,
    ) -> usize {
        // PERF: Create local MoveList (matches C++ pattern - goes out of scope after scoring)
        let mut ml = MoveList::new(); // move generation
        generate_captures_unchecked(pos, &mut ml);

        // Debug validation: verify all generated moves are actually captures
        if cfg!(debug_assertions) {
            for &m in ml.as_slice() {
                let is_capture = pos.capture_stage(m);
                let is_en_passant = m.move_type() == MoveType::EnPassant;
                let has_piece_on_to = pos.piece_on(m.to_sq()) != Piece::NoPiece;

                if !is_capture && !is_en_passant {
                    panic!(
                        "Move generator produced non-capture move when GenType::Captures was requested"
                    );
                }

                if !is_en_passant && !has_piece_on_to && m.promotion_type() != PieceType::Queen {
                    panic!("Move generator produced capture move to empty square");
                }
            }
        }

        let mut count = self.cur;

        let threats = if ml.is_empty() {
            0
        } else {
            pos.threats_by(ALL_PIECES)
        };

        for &m in ml.as_slice() {
            let to = m.to_sq();
            let captured = pos.piece_on(to);

            // For en passant moves, the captured piece is not on the destination square
            // For queen promotions, they're treated as "capture stage" even if non-capturing
            debug_assert!(
                captured != Piece::NoPiece
                    || m.move_type() == MoveType::EnPassant
                    || m.promotion_type() == PieceType::Queen,
                "Capture moves must capture something (or be en passant or queen promotion): move {} to {:?} has no piece",
                m,
                to
            );

            // Score based on MVV-LVA and history - exact match to C++ movepick.cpp
            // Note: For en passant and non-capturing queen promos, captured = NoPiece,
            // so type_of(NoPiece) = NoPieceType and PIECE_VALUE[NoPiece] = 0
            let value = (**CaptureIndex::new(pos, m, threats).entry(capture_history)) as i32
                + SCALED_PIECE_VALUE_7[captured as usize];

            // Per 8551f86e: removed check bonus for captures

            // SAFETY: indices are bounded by the legal move count, below MOVE_LIST_CAPACITY
            unsafe {
                self.moves
                    .get_unchecked_mut(count)
                    .write(ExtMove::with_value(m, value))
            };
            count += 1;
        }

        debug_assert!(count <= MOVE_LIST_CAPACITY, "Generated too many moves");
        count
    }

    /// Generate the quiet moves and score them for ordering (C++ `generate_and_score<QUIETS>`).
    #[inline(always)]
    fn generate_and_score_quiets(&mut self, ctx: &MovePickerContext<'_>) -> usize {
        let pos = ctx.pos;

        // PERF: Create local MoveList (matches C++ pattern - goes out of scope after scoring)
        let mut ml = MoveList::new(); // move generation
        generate_quiets_unchecked(pos, &mut ml);

        let mut count = self.cur;
        let us = pos.side_to_move();

        let main_hist = &ctx.main_history[us as usize];
        let pawn_entry = ctx.pawn_history;
        let cont_history = ctx.continuation_history;

        // Compute threat bitboards for move ordering
        // Per 20bc1955: extended to include Pawn (=0) and King
        // Upstream (SF18): threatByLesser[KING] is 0 (kings have no lesser attacker relevant here)
        let threat_by_lesser_pawn: Bitboard = 0;
        let threat_by_lesser_knight_bishop = pos.threats_by(PieceType::Pawn);
        let threat_by_lesser_rook = threat_by_lesser_knight_bishop
            | pos.threats_by(PieceType::Knight)
            | pos.threats_by(PieceType::Bishop);
        let threat_by_lesser_queen = threat_by_lesser_rook | pos.threats_by(PieceType::Rook);
        let threat_by_lesser_king: Bitboard = 0;
        // Indexed by PieceType (NoPieceType, Pawn, Knight, Bishop, Rook, Queen, King, 7)
        let threats: [Bitboard; 8] = [
            0,
            threat_by_lesser_pawn,
            threat_by_lesser_knight_bishop,
            threat_by_lesser_knight_bishop,
            threat_by_lesser_rook,
            threat_by_lesser_queen,
            threat_by_lesser_king,
            0,
        ];

        // Hoist the continuation-history table pointers out of the loop: the stores to `self.moves` could alias the
        // slice contents as far as the compiler knows, which forces them to be reloaded for every move.
        debug_assert!(
            cont_history.len() >= 6,
            "generate_and_score_quiets requires 6 continuation history entries"
        );
        // SAFETY: main-search callers pass a 6-element array (debug_assert above), so indices 0..=3 and 5 are in bounds.
        let (ch0, ch1, ch2, ch3, ch5) = unsafe {
            (
                *cont_history.get_unchecked(0),
                *cont_history.get_unchecked(1),
                *cont_history.get_unchecked(2),
                *cont_history.get_unchecked(3),
                *cont_history.get_unchecked(5),
            )
        };
        // Low ply history row for this ply, if the table is in use (loop invariant).
        let lph_row = (self.ply < LOW_PLY_HISTORY_SIZE as i32)
            .then(|| &ctx.low_ply_history[self.ply as usize]);

        for &m in ml.as_slice() {
            let from = m.from_sq();
            let to = m.to_sq();
            let pc = pos.moved_piece(m);
            let pt = type_of(pc);

            // Note: Some special moves (en passant, castling) may have special handling
            // so we don't assert that the destination square is empty

            // History scores - exact match to C++ lines 160-166
            // Per 7b7a9485: use m.raw() instead of from_to(m)
            let mut value = 2 * (*main_hist[m.raw() as usize]) as i32;
            // pawn_entry is already the entry for this position
            value += 2 * pawn_entry[pc as usize][to as usize].get() as i32;

            // Continuation history - C++ accesses fixed indices without bounds checking
            // We access the exact same indices: 0, 1, 2, 3, and 5 (skipping 4)
            value += ch0[pc as usize][to as usize].get() as i32;
            value += ch1[pc as usize][to as usize].get() as i32;
            value += ch2[pc as usize][to as usize].get() as i32;
            value += ch3[pc as usize][to as usize].get() as i32;
            value += ch5[pc as usize][to as usize].get() as i32;

            // Penalty for moving to a square threatened by a lesser piece,
            // or bonus for escaping an attack by a lesser piece.
            let threat_bb = threats[pt as usize];
            let delta = ((threat_bb & square_bb_pub(from)) != 0) as i32
                - ((threat_bb & square_bb_pub(to)) != 0) as i32;
            value += SCALED_PIECE_VALUE_20[make_piece(Color::White, pt) as usize] * delta;

            // Low ply history bonus - exact match to C++ lines 180-181
            // Per 7b7a9485: use m.raw() instead of from_to(m)
            if let Some(row) = lph_row {
                value += 8 * (*row[m.raw() as usize]) as i32 / (1 + self.ply);
            }

            // bonus for checks
            if (pos.check_squares(pt) & square_bb_pub(to)) != 0 && pos.see_ge(m, -75) {
                value += 16384;
            }

            // SAFETY: indices are bounded by the legal move count, below MOVE_LIST_CAPACITY
            unsafe {
                self.moves
                    .get_unchecked_mut(count)
                    .write(ExtMove::with_value(m, value))
            };
            count += 1;
        }

        debug_assert!(count <= MOVE_LIST_CAPACITY, "Generated too many moves");
        count
    }

    /// Generate the evasions and score them for ordering (C++ `generate_and_score<EVASIONS>`).
    #[inline(always)]
    fn generate_and_score_evasions(&mut self, ctx: &MovePickerContext<'_>) -> usize {
        let pos = ctx.pos;

        // PERF: Create local MoveList (matches C++ pattern - goes out of scope after scoring)
        let mut ml = MoveList::new(); // move generation
        generate_evasions_unchecked(pos, &mut ml);

        let mut count = self.cur;
        let us = pos.side_to_move();

        debug_assert!(
            pos.checkers() != 0,
            "Evasions should only be generated when in check"
        );
        let main_hist = &ctx.main_history[us as usize];
        debug_assert!(
            !ctx.continuation_history.is_empty(),
            "Evasion scoring requires at least one continuation history entry"
        );
        // SAFETY: cont_history has at least 1 element (qsearch passes exactly 1, the main search 6).
        let ch0 = unsafe { *ctx.continuation_history.get_unchecked(0) };

        for &m in ml.as_slice() {
            let to = m.to_sq();
            let pc = pos.moved_piece(m);

            // Exact match to C++ lines 186-193
            let value = if pos.capture_stage(m) {
                let captured = pos.piece_on(to);

                // For en passant moves, the captured piece is not on the destination square
                // For queen promotions, they're treated as "capture stage" even if non-capturing
                debug_assert!(
                    captured != Piece::NoPiece
                        || m.move_type() == MoveType::EnPassant
                        || m.promotion_type() == PieceType::Queen,
                    "Capture evasion must capture something (or be en passant or queen promotion): move {} to {:?} has no piece",
                    m,
                    to
                );

                // C++ movepick.cpp score<EVASIONS>:
                //     m.value = PieceValue[capturedPiece] + (1 << 28);
                // with `capturedPiece = pos.piece_on(to)`. There is deliberately NO
                // special casing: an en-passant capture's destination square is empty
                // and a non-capturing queen promotion's destination square is empty, so
                // both score PieceValue[NO_PIECE] == 0 + (1 << 28) and therefore sort
                // last among capture-stage evasions.
                PIECE_VALUE[captured as usize] + (1 << 28)
            } else {
                // Per fb41f295: removed low ply history for evasions
                // Per 7b7a9485: use m.raw() instead of from_to(m)
                (*main_hist[m.raw() as usize]) as i32 + ch0[pc as usize][to as usize].get() as i32
            };

            // SAFETY: indices are bounded by the legal move count, below MOVE_LIST_CAPACITY
            unsafe {
                self.moves
                    .get_unchecked_mut(count)
                    .write(ExtMove::with_value(m, value))
            };
            count += 1;
        }

        debug_assert!(count <= MOVE_LIST_CAPACITY, "Generated too many moves");
        count
    }

    /// Partial insertion sort - sorts moves above threshold to the front
    /// Exact match to C++ implementation at movepick.cpp
    ///
    /// Sort moves in descending order up to and including a given limit.
    /// The order of moves smaller than the limit is left unspecified.
    fn partial_insertion_sort(&mut self, begin: usize, end: usize, limit: i32) {
        debug_assert!(begin <= end, "Invalid range for partial_insertion_sort");
        debug_assert!(end <= MOVE_LIST_CAPACITY, "End index out of bounds");

        if end - begin <= 1 {
            return;
        }

        // With two moves only the second can displace the first. Keep ties stable.
        if end - begin == 2 {
            // SAFETY: `begin` and `begin + 1` are initialized ExtMoves (`end - begin == 2`).
            unsafe {
                let m0 = self.get_move(begin);
                let m1 = self.get_move(begin + 1);
                if m1.value >= limit && m0.value < m1.value {
                    self.set_move(begin, m1);
                    self.set_move(begin + 1, m0);
                }
            }
            return;
        }

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512dq",
            target_feature = "avx512vbmi",
            target_feature = "avx512vbmi2"
        ))]
        if limit != i32::MIN && end - begin <= 64 {
            // SAFETY: the ICL feature set is guaranteed by the cfg gate (compile time), and
            // indices begin..end (2 to 64 of them) have been initialized by scoring functions.
            unsafe {
                quiet_router::route_quiets(
                    self.moves.as_mut_ptr().add(begin).cast(),
                    end - begin,
                    limit,
                );
            }
            return;
        }

        let mut sorted_end = begin;
        let mut p = begin;

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512dq"
        ))]
        {
            // SAFETY: avx512f and avx512dq are guaranteed by the cfg gate on this block (compile time).
            let mut sorter = unsafe { avx512_move_sorter::MoveSorter::new() };

            while p < end {
                // SAFETY: indices begin..end have been initialized by scoring functions and are below MOVE_LIST_CAPACITY.
                unsafe {
                    if self.get_value(p) >= limit {
                        if sorted_end - begin >= avx512_move_sorter::MoveSorter::MAX_ELEMENTS {
                            break;
                        }
                        sorter.insert(self.get_move(p));
                        self.set_move(p, self.get_move(sorted_end));
                        sorted_end += 1;
                    }
                }
                p += 1;
            }

            // SAFETY: the first sorted_end - begin entries are initialized ExtMoves.
            unsafe {
                sorter.write_sorted(
                    self.moves.as_mut_ptr().add(begin).cast(),
                    sorted_end - begin,
                );
            }
        }
        #[cfg(all(
            any(target_arch = "x86_64", target_arch = "aarch64"),
            not(all(
                target_arch = "x86_64",
                target_feature = "avx512f",
                target_feature = "avx512dq"
            ))
        ))]
        {
            let mut sorter = ranking_move_sorter::MoveSorter::new();
            let mut count = 0;
            // Captures and evasions all qualify, so there is no partition to maintain.
            if limit == i32::MIN {
                count = (end - begin).min(ranking_move_sorter::MoveSorter::MAX_ELEMENTS);
                for i in 0..count {
                    // SAFETY: indices begin..begin+count are within begin..end <= MOVE_LIST_CAPACITY
                    // and initialized by scoring functions.
                    unsafe {
                        let em = self.get_move(begin + i);
                        sorter.values[i] = em.value;
                        sorter.moves[i].write(em);
                    }
                }
                p = begin + count;
            } else {
                while p < end && count < ranking_move_sorter::MoveSorter::MAX_ELEMENTS {
                    // SAFETY: indices begin..end have been initialized by scoring functions and are
                    // below MOVE_LIST_CAPACITY, and begin + count <= p.
                    unsafe {
                        let em = self.get_move(p);
                        let keep = em.value >= limit;

                        sorter.values[count] = em.value;
                        sorter.moves[count].write(em);

                        let src = if keep { begin + count } else { p };
                        self.set_move(p, self.get_move(src));
                        count += keep as usize;
                    }
                    p += 1;
                }
            }
            // SAFETY: the first `count` sorter moves were written above, and begin + count <= end
            // slots follow `begin`.
            unsafe {
                sorter.write_sorted(self.moves.as_mut_ptr().add(begin).cast(), count);
            }
            sorted_end += count;
        }

        while p < end {
            // SAFETY: indices begin..end have been initialized by scoring functions and are below MOVE_LIST_CAPACITY.
            unsafe {
                if self.get_value(p) >= limit {
                    let tmp = self.get_move(p);
                    self.set_move(p, self.get_move(sorted_end));

                    let mut q = sorted_end;
                    sorted_end += 1;
                    while q > begin && self.get_value(q - 1) < tmp.value {
                        self.set_move(q, self.get_move(q - 1));
                        q -= 1;
                    }
                    self.set_move(q, tmp);
                }
            }
            p += 1;
        }
    }

    /// Select next move matching a predicate.
    ///
    /// Pass the already-loaded current ExtMove to the predicate.  The C++
    /// pointer implementation naturally reuses `*cur`; doing the same here
    /// avoids reloading through `MaybeUninit` for the common SEE filters.
    /// This matches the C++ template implementation at movepick.cpp
    ///
    /// Returns the next move satisfying a predicate function.
    /// This never returns the TT move, as it was emitted before.
    #[inline]
    fn select<F>(&mut self, mut filter: F) -> Move
    where
        F: FnMut(&mut Self, ExtMove) -> bool,
    {
        while self.cur < self.end_cur {
            // SAFETY: indices 0..end_cur have been initialized by scoring functions
            let em = unsafe { self.get_move(self.cur) };
            if em.mv != self.tt_move {
                if filter(self, em) {
                    self.cur += 1;
                    return em.mv;
                }
            }
            self.cur += 1;
        }
        Move::none()
    }

    /// Get the next move from the move picker (main search / qsearch).
    /// Exact match to C++ implementation at movepick.cpp
    /// NOT inlined to match C++ (next_move is a separate function in C++ binary)
    ///
    /// This is the most important method of the MovePicker class. We emit one
    /// new legal move on every call until there are no more moves left,
    /// picking the move with the highest score from a list of generated moves.
    #[inline(never)]
    pub fn next_move(&mut self, ctx: &MovePickerContext<'_>) -> Move {
        const GOOD_QUIET_THRESHOLD: i32 = -14000; // C++ `goodQuietThreshold`

        loop {
            match self.stage {
                Stage::TT => {
                    self.stage = Stage::InitFirstStage;
                    return self.tt_move;
                }

                Stage::InitFirstStage => {
                    self.cur = 0;
                    self.end_bad_moves = 0;

                    self.end_cur = if self.first_stage == Stage::Evasion {
                        self.generate_and_score_evasions(ctx)
                    } else {
                        self.generate_and_score_captures(ctx.pos, ctx.capture_history)
                    };

                    self.partial_insertion_sort(self.cur, self.end_cur, i32::MIN);

                    self.stage = self.first_stage;
                }

                Stage::GoodCapture => {
                    let pos = ctx.pos;
                    let m = self.select(|mp, cur_move| {
                        if pos.see_ge(cur_move.mv, -cur_move.value / 18) {
                            true
                        } else {
                            // SAFETY: `end_bad_moves` trails the select cursor, so it is below the number of
                            // generated moves, which is below MOVE_LIST_CAPACITY.
                            unsafe { mp.set_move(mp.end_bad_moves, cur_move) };
                            mp.end_bad_moves += 1;
                            false
                        }
                    });

                    if m != Move::none() {
                        return m;
                    }

                    self.end_bad_captures = self.end_bad_moves;

                    if !self.skip_quiets {
                        // initialize quiet moves
                        self.cur = self.end_bad_moves;
                        self.end_cur = self.generate_and_score_quiets(ctx);

                        self.partial_insertion_sort(self.cur, self.end_cur, -3560 * self.depth);

                        self.stage = Stage::GoodQuiet;
                        continue;
                    }

                    // Prepare the pointers to loop over the bad captures
                    self.cur = 0;
                    self.end_cur = self.end_bad_moves;

                    self.stage = Stage::BadMoves;
                }

                Stage::GoodQuiet => {
                    let m = self.select(|mp, cur_move| {
                        if cur_move.value > GOOD_QUIET_THRESHOLD {
                            true
                        } else {
                            // SAFETY: `end_bad_moves` trails the select cursor, so it is below the number of
                            // generated moves, which is below MOVE_LIST_CAPACITY.
                            unsafe { mp.set_move(mp.end_bad_moves, cur_move) };
                            mp.end_bad_moves += 1;
                            false
                        }
                    });

                    if m != Move::none() {
                        return m;
                    }

                    // Prepare the pointers to loop over the bad captures
                    self.cur = 0;
                    self.end_cur = self.end_bad_moves;

                    self.stage = Stage::BadMoves;
                }

                Stage::BadMoves | Stage::QSearch | Stage::Evasion => {
                    return self.select(|_, _| true);
                }

                Stage::Probcut => {
                    let pos = ctx.pos;
                    return self.select(|mp, cur_move| pos.see_ge(cur_move.mv, mp.threshold));
                }
            }
        }
    }

    /// Get the next move from a ProbCut move picker (captures with SEE >= threshold).
    #[inline(never)]
    pub fn next_move_probcut(
        &mut self,
        pos: &Position,
        capture_history: &CapturePieceToHistory,
    ) -> Move {
        loop {
            match self.stage {
                Stage::TT => {
                    self.stage = Stage::InitFirstStage;
                    return self.tt_move;
                }

                Stage::InitFirstStage => {
                    self.cur = 0;
                    self.end_bad_moves = 0;
                    self.end_cur = self.generate_and_score_captures(pos, capture_history);
                    self.partial_insertion_sort(self.cur, self.end_cur, i32::MIN);
                    self.stage = self.first_stage;
                }

                Stage::Probcut => {
                    return self.select(|mp, cur_move| pos.see_ge(cur_move.mv, mp.threshold));
                }

                _ => unreachable!("next_move_probcut called on non-ProbCut MovePicker"),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512dq"
    ))]
    fn test_avx512_move_sorter_ordering_and_packing() {
        let values = [7, -3, 42, 0, 19, -100, 8, 5, 31, -1, 12, 4, 27, -7, 16, 2];
        let mut expected: Vec<(i32, u16)> = values
            .iter()
            .enumerate()
            .map(|(i, &value)| (value, 100 + i as u16))
            .collect();
        expected.sort_by_key(|e| core::cmp::Reverse(e.0));

        // SAFETY: avx512f and avx512dq are guaranteed by the cfg gate on this test (compile time).
        let mut sorter = unsafe { avx512_move_sorter::MoveSorter::new() };
        for &(value, raw) in expected.iter().rev() {
            // Insert in a deliberately different order from the expected sort.
            // SAFETY: avx512f and avx512dq are guaranteed by the cfg gate on this test; `sorter` was created above.
            unsafe {
                sorter.insert(ExtMove::with_value(Move::new(raw), value));
            }
        }

        let mut output = [ExtMove::new(Move::none()); 16];
        // SAFETY: this test is cfg-gated on `target_feature = "avx512f"` and `"avx512dq"` (compile time), so the
        // AVX-512 intrinsics are available; `output` holds 16 ExtMoves and `write_sorted` writes at most `count` = 16.
        unsafe {
            sorter.write_sorted(output.as_mut_ptr(), output.len());
        }

        for (actual, &(value, raw)) in output.iter().zip(expected.iter()) {
            assert_eq!(actual.value, value);
            assert_eq!(actual.mv.raw(), raw);
        }
    }

    fn setup_position(fen: &str) -> Position {
        crate::bitboard::init();
        let mut pos = Position::default();
        pos.set_fen(fen, false).unwrap();
        pos
    }

    fn create_empty_histories() -> (
        Box<ButterflyHistory>,
        Box<LowPlyHistory>,
        Box<CapturePieceToHistory>,
        Box<AtomicPawnHistoryEntry>,
        Vec<Box<PieceToHistory>>,
    ) {
        let main_history = new_butterfly_history();
        let low_ply_history = new_low_ply_history();
        let capture_history = new_capture_piece_to_history();
        // Create atomic pawn entry for tests
        let pawn_entry = new_atomic_pawn_entry();
        let mut cont_history = Vec::new();
        for _ in 0..6 {
            cont_history.push(new_piece_to_history());
        }
        (
            main_history,
            low_ply_history,
            capture_history,
            pawn_entry,
            cont_history,
        )
    }

    #[test]
    fn test_movepicker_basic() {
        let pos = setup_position("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");

        let (main_history, low_ply_history, capture_history, pawn_history, cont_history) =
            create_empty_histories();
        let cont_refs: Vec<&PieceToHistory> = cont_history.iter().map(|h| h.as_ref()).collect();

        let ctx = MovePickerContext {
            pos: &pos,
            main_history: main_history.as_ref(),
            low_ply_history: low_ply_history.as_ref(),
            capture_history: capture_history.as_ref(),
            continuation_history: &cont_refs,
            pawn_history: pawn_history.as_ref(),
        };
        let mut mp = MovePicker::new_main(&pos, Move::none(), 5, 0);

        // Should generate moves
        let mut count = 0;
        let mut moves_seen = HashSet::new();
        loop {
            let m = mp.next_move(&ctx);
            if m == Move::none() {
                break;
            }
            assert!(pos.legal(m), "Move must be legal");
            assert!(
                !moves_seen.contains(&m),
                "No duplicate moves should be generated"
            );
            moves_seen.insert(m);
            count += 1;
        }
        assert_eq!(count, 20, "Starting position has 20 legal moves");
    }

    #[test]
    fn test_movepicker_captures_only() {
        // Position with captures available
        let pos =
            setup_position("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1");

        let capture_history = new_capture_piece_to_history();

        let mut mp = MovePicker::new_probcut(&pos, Move::none(), 0);

        // Should only generate captures that pass SEE threshold
        let mut count = 0;
        loop {
            let m = mp.next_move_probcut(&pos, capture_history.as_ref());
            if m == Move::none() {
                break;
            }
            assert!(
                pos.capture_stage(m),
                "ProbCut should only generate captures"
            );
            assert!(
                pos.see_ge(m, 0),
                "ProbCut captures should pass SEE threshold"
            );
            count += 1;
        }
        assert!(count > 0, "Should generate at least one capture");
    }

    /// Every build's partial insertion sort (including the AVX-512 ICL quiet router) leaves
    /// the whole list, the unsorted tail included, exactly as the scalar C++ loop does.
    #[test]
    fn partial_sort_matches_the_scalar_loop() {
        fn scalar(list: &mut [ExtMove], limit: i32) {
            let mut sorted_end = 0;
            for p in 0..list.len() {
                if list[p].value >= limit {
                    let tmp = list[p];
                    list[p] = list[sorted_end];
                    let mut q = sorted_end;
                    sorted_end += 1;
                    while q > 0 && list[q - 1].value < tmp.value {
                        list[q] = list[q - 1];
                        q -= 1;
                    }
                    list[q] = tmp;
                }
            }
        }

        let pos = Position::default();
        let mut picker = MovePicker::new_probcut(&pos, Move::none(), 0);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rand = move |bound: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % bound
        };
        for round in 0..20_000 {
            let n = 2 + rand(80) as usize;
            // Narrow value ranges give many ties, wide ones the full quiet score range.
            let (span, offset) = if round % 2 == 0 {
                (16, 8)
            } else {
                (700_000, 76_000)
            };
            let limit = rand(span) as i32 - offset;
            let mut expected: Vec<ExtMove> = (0..n)
                .map(|i| ExtMove::with_value(Move::new(i as u16 + 1), rand(span) as i32 - offset))
                .collect();
            for (i, em) in expected.iter().enumerate() {
                picker.moves[i].write(*em);
            }
            scalar(&mut expected, limit);
            picker.partial_insertion_sort(0, n, limit);
            for (i, want) in expected.iter().enumerate() {
                // SAFETY: entries 0..n were initialized above.
                let got = unsafe { picker.get_move(i) };
                assert_eq!(
                    (got.mv, got.value),
                    (want.mv, want.value),
                    "n={n} limit={limit} index={i}"
                );
            }
        }
    }

    #[test]
    fn partial_sort_rejects_the_first_move_below_the_limit() {
        let pos = Position::default();
        let mut picker = MovePicker::new_probcut(&pos, Move::none(), 0);
        // More than 16 qualifying moves exercises the scalar tail in AVX-512 builds.
        let values = [
            -4, 3, 7, 1, 2, 5, 6, 3, 2, 1, 5, -3, 3, 3, 2, 5, 6, 0, 9, -2, 4,
        ];
        let mut expected = Vec::new();
        for (i, value) in values.into_iter().enumerate() {
            let mv = Move::new(100 + i as u16);
            picker.moves[i].write(ExtMove::with_value(mv, value));
            if value >= 0 {
                expected.push((value, mv));
            }
        }
        expected.sort_by_key(|entry| core::cmp::Reverse(entry.0));
        picker.partial_insertion_sort(0, values.len(), 0);
        // SAFETY: every entry in this range was initialized above.
        let actual: Vec<_> = (0..values.len())
            .map(|i| unsafe { picker.get_move(i) })
            .collect();
        for (got, (value, mv)) in actual.iter().zip(expected.iter()) {
            assert_eq!((got.value, got.mv), (*value, *mv));
        }
        assert!(actual[expected.len()..].iter().all(|entry| entry.value < 0));
        let mut ids: Vec<_> = actual.iter().map(|entry| entry.mv.raw()).collect();
        ids.sort_unstable();
        assert_eq!(ids, (100..100 + values.len() as u16).collect::<Vec<_>>());
    }

    #[test]
    fn test_movepicker_evasions() {
        // Position with king in check
        let pos = setup_position("4k3/8/8/8/8/2q5/8/4K3 w - - 0 1");

        let (main_history, low_ply_history, capture_history, pawn_history, cont_history) =
            create_empty_histories();
        let cont_refs: Vec<&PieceToHistory> = cont_history.iter().map(|h| h.as_ref()).collect();

        let ctx = MovePickerContext {
            pos: &pos,
            main_history: main_history.as_ref(),
            low_ply_history: low_ply_history.as_ref(),
            capture_history: capture_history.as_ref(),
            continuation_history: &cont_refs,
            pawn_history: pawn_history.as_ref(),
        };
        let mut mp = MovePicker::new_main(&pos, Move::none(), 5, 0);

        // Should only generate evasions
        let mut count = 0;
        loop {
            let m = mp.next_move(&ctx);
            if m == Move::none() {
                break;
            }
            // All moves should be king moves (only way to evade in this position)
            assert_eq!(
                m.from_sq(),
                Square::SQ_E1,
                "All evasions should be king moves"
            );
            count += 1;
        }
        assert!(count > 0, "Should generate at least one evasion");
    }

    #[test]
    fn test_bad_capture_handling() {
        // Position where bad captures will be separated
        // Covers the bad-capture handling fix.
        // Using a position with clear capture opportunities
        let pos =
            setup_position("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");

        let (main_history, low_ply_history, capture_history, pawn_history, cont_history) =
            create_empty_histories();
        let cont_refs: Vec<&PieceToHistory> = cont_history.iter().map(|h| h.as_ref()).collect();

        let ctx = MovePickerContext {
            pos: &pos,
            main_history: main_history.as_ref(),
            low_ply_history: low_ply_history.as_ref(),
            capture_history: capture_history.as_ref(),
            continuation_history: &cont_refs,
            pawn_history: pawn_history.as_ref(),
        };
        let mut mp = MovePicker::new_main(&pos, Move::none(), 10, 0);

        let mut captures = Vec::new();
        let mut quiets = Vec::new();
        let mut bad_captures_started = false;
        let mut bad_quiets_started = false;

        loop {
            let m = mp.next_move(&ctx);
            if m == Move::none() {
                break;
            }

            if pos.capture_stage(m) {
                // Track when bad captures start appearing
                if !bad_captures_started && !quiets.is_empty() {
                    bad_captures_started = true;
                }
                captures.push(m);
            } else {
                // Track when bad quiets start appearing
                if !bad_quiets_started && bad_captures_started {
                    bad_quiets_started = true;
                }
                quiets.push(m);
            }
        }

        // Verify move ordering: good captures -> good quiets -> bad captures -> bad quiets
        assert!(!captures.is_empty(), "Should have some captures");
        assert!(!quiets.is_empty(), "Should have some quiet moves");

        // Bad captures should come after good quiets
        assert!(bad_captures_started, "Bad captures should be generated");
    }

    #[test]
    fn test_move_ordering_consistency() {
        // Test that move ordering is consistent across multiple calls
        let pos =
            setup_position("rnbqkb1r/pppp1ppp/5n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4");

        let (main_history, low_ply_history, capture_history, pawn_history, cont_history) =
            create_empty_histories();
        let cont_refs: Vec<&PieceToHistory> = cont_history.iter().map(|h| h.as_ref()).collect();

        let ctx = MovePickerContext {
            pos: &pos,
            main_history: main_history.as_ref(),
            low_ply_history: low_ply_history.as_ref(),
            capture_history: capture_history.as_ref(),
            continuation_history: &cont_refs,
            pawn_history: pawn_history.as_ref(),
        };

        // Generate moves twice with same parameters
        let mut moves1 = Vec::new();
        let mut mp1 = MovePicker::new_main(&pos, Move::none(), 5, 0);

        loop {
            let m = mp1.next_move(&ctx);
            if m == Move::none() {
                break;
            }
            moves1.push(m);
        }

        let mut moves2 = Vec::new();
        let mut mp2 = MovePicker::new_main(&pos, Move::none(), 5, 0);

        loop {
            let m = mp2.next_move(&ctx);
            if m == Move::none() {
                break;
            }
            moves2.push(m);
        }

        // Move ordering should be deterministic
        assert_eq!(
            moves1.len(),
            moves2.len(),
            "Should generate same number of moves"
        );
        for i in 0..moves1.len() {
            assert_eq!(
                moves1[i], moves2[i],
                "Move ordering should be consistent at index {}",
                i
            );
        }
    }

    #[test]
    fn test_skip_quiets() {
        let pos =
            setup_position("rnbqkb1r/pppp1ppp/5n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4");

        let (main_history, low_ply_history, capture_history, pawn_history, cont_history) =
            create_empty_histories();
        let cont_refs: Vec<&PieceToHistory> = cont_history.iter().map(|h| h.as_ref()).collect();

        let ctx = MovePickerContext {
            pos: &pos,
            main_history: main_history.as_ref(),
            low_ply_history: low_ply_history.as_ref(),
            capture_history: capture_history.as_ref(),
            continuation_history: &cont_refs,
            pawn_history: pawn_history.as_ref(),
        };
        let mut mp = MovePicker::new_main(&pos, Move::none(), 5, 0);

        mp.skip_quiet_moves();

        // Should only generate captures when quiets are skipped
        loop {
            let m = mp.next_move(&ctx);
            if m == Move::none() {
                break;
            }
            assert!(
                pos.capture_stage(m),
                "When skip_quiets is true, only captures should be generated"
            );
        }
    }

    #[test]
    fn test_tt_move_filtering() {
        let pos = setup_position("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");

        let (main_history, low_ply_history, capture_history, pawn_history, cont_history) =
            create_empty_histories();
        let cont_refs: Vec<&PieceToHistory> = cont_history.iter().map(|h| h.as_ref()).collect();

        // Use e2e4 as TT move
        let tt_move = Move::from_to(Square::SQ_E2, Square::SQ_E4);

        let ctx = MovePickerContext {
            pos: &pos,
            main_history: main_history.as_ref(),
            low_ply_history: low_ply_history.as_ref(),
            capture_history: capture_history.as_ref(),
            continuation_history: &cont_refs,
            pawn_history: pawn_history.as_ref(),
        };
        let mut mp = MovePicker::new_main(&pos, tt_move, 5, 0);

        // First move should be TT move
        let first = mp.next_move(&ctx);
        assert_eq!(first, tt_move, "TT move should be returned first");

        // TT move should not appear again
        loop {
            let m = mp.next_move(&ctx);
            if m == Move::none() {
                break;
            }
            assert_ne!(m, tt_move, "TT move should not be returned twice");
        }
    }

    #[test]
    fn test_probcut_threshold() {
        // Position with various captures of different values
        let pos =
            setup_position("rnbqk2r/pppp1ppp/5n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 1");

        let capture_history = new_capture_piece_to_history();

        // Test with high threshold - should only get very good captures
        let mut mp = MovePicker::new_probcut(&pos, Move::none(), 300);

        loop {
            let m = mp.next_move_probcut(&pos, capture_history.as_ref());
            if m == Move::none() {
                break;
            }
            assert!(
                pos.capture_stage(m),
                "ProbCut should only generate captures"
            );
            assert!(
                pos.see_ge(m, 300),
                "All moves should pass the high SEE threshold"
            );
        }
    }

    #[test]
    fn test_movepicker_with_fresh_continuation_history() {
        // Fresh (zeroed) continuation history
        let pos = setup_position("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");

        let main_history = new_butterfly_history();
        let low_ply_history = new_low_ply_history();
        let capture_history = new_capture_piece_to_history();
        let pawn_entry = new_atomic_pawn_entry();

        // Six zeroed tables, as the main search requires
        let mut cont_history_storage = vec![];
        for _ in 0..6 {
            cont_history_storage.push(new_piece_to_history());
        }
        let cont_history: Vec<&PieceToHistory> =
            cont_history_storage.iter().map(|h| h.as_ref()).collect();

        let ctx = MovePickerContext {
            pos: &pos,
            main_history: main_history.as_ref(),
            low_ply_history: low_ply_history.as_ref(),
            capture_history: capture_history.as_ref(),
            continuation_history: &cont_history,
            pawn_history: pawn_entry.as_ref(),
        };
        let mut mp = MovePicker::new_main(&pos, Move::none(), 5, 0);

        // Should still work with empty continuation history
        let mut count = 0;
        loop {
            let m = mp.next_move(&ctx);
            if m == Move::none() {
                break;
            }
            assert!(pos.legal(m));
            count += 1;
        }
        assert_eq!(
            count, 20,
            "Should generate all moves even with empty continuation history"
        );
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "ProbCut MovePicker cannot be created when king is in check")]
    fn test_probcut_with_check_should_panic() {
        // Position with king in check - ProbCut should panic
        let pos = setup_position("4k3/8/8/8/8/2q5/8/4K3 w - - 0 1");

        assert!(pos.checkers() != 0, "Position should have king in check");

        // Use a king move instead of Move::none() to avoid Move validation issues
        let king_move = Move::from_to(Square::SQ_E1, Square::SQ_D1);

        // This should panic because king is in check
        let _mp = MovePicker::new_probcut(&pos, king_move, 0);
    }

    #[test]
    fn test_probcut_valid_position() {
        // Position without check - should work fine
        let pos =
            setup_position("rnbqk2r/pppp1ppp/5n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 1");

        assert_eq!(pos.checkers(), 0, "Position should not have king in check");

        let capture_history = new_capture_piece_to_history();

        // This should work fine
        let mut mp = MovePicker::new_probcut(&pos, Move::none(), 0);

        // Verify it generates captures
        let mut count = 0;
        loop {
            let m = mp.next_move_probcut(&pos, capture_history.as_ref());
            if m == Move::none() {
                break;
            }
            assert!(
                pos.capture_stage(m),
                "ProbCut should only generate captures"
            );
            count += 1;
        }
        assert!(count > 0, "Should generate at least one capture");
    }

    #[test]
    fn test_debug_assertions_validation() {
        // Test various debug assertion conditions
        let pos = setup_position("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");

        // Test with valid parameters
        let _mp = MovePicker::new_main(&pos, Move::none(), 5, 10);

        // Test with valid TT move
        let tt_move = Move::from_to(Square::SQ_E2, Square::SQ_E4);
        let _mp2 = MovePicker::new_main(&pos, tt_move, 10, 5);
    }
}
