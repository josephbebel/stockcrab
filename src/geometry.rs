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

//! Ray space - Rust port of Stockfish's geometry.h
//!
//! The board seen from a focus square, as 64 bytes: eight rays (N, NE, E, SE, S, SW, W, NW) of
//! eight squares each. Byte 0 of a ray is a knight square, bytes 1..7 run outward along the ray.
//! Squares off the board are `SQ_NONE`. Threats to and from the focus square are then masks over
//! these bytes. The module is only built for the AVX-512 ICL threat updates (C++
//! `USE_AVX512ICL`), which are its only users.

#![allow(unsafe_op_in_unsafe_fn)]

use crate::types::{Piece, Square};
use core::arch::x86_64::*;

/// C++ `SQ_NONE`: a ray-space byte that lies off the board.
pub const SQ_NONE: u8 = 64;

/// C++ `Permuations`: for each focus square, the square at each ray-space byte (`SQ_NONE` off
/// the board).
pub static PERMUTATIONS: [[u8; 64]; 64] = {
    #[rustfmt::skip]
    const OFFSETS: [(i8, i8); 64] = [
        (2, -1),  (1, 0),   (2, 0),   (3, 0),   (4, 0),   (5, 0),   (6, 0),   (7, 0),    // N
        (2, 1),   (1, 1),   (2, 2),   (3, 3),   (4, 4),   (5, 5),   (6, 6),   (7, 7),    // NE
        (1, 2),   (0, 1),   (0, 2),   (0, 3),   (0, 4),   (0, 5),   (0, 6),   (0, 7),    // E
        (-1, 2),  (-1, 1),  (-2, 2),  (-3, 3),  (-4, 4),  (-5, 5),  (-6, 6),  (-7, 7),   // SE
        (-2, 1),  (-1, 0),  (-2, 0),  (-3, 0),  (-4, 0),  (-5, 0),  (-6, 0),  (-7, 0),   // S
        (-2, -1), (-1, -1), (-2, -2), (-3, -3), (-4, -4), (-5, -5), (-6, -6), (-7, -7),  // SW
        (-1, -2), (0, -1),  (0, -2),  (0, -3),  (0, -4),  (0, -5),  (0, -6),  (0, -7),   // W
        (1, -2),  (1, -1),  (2, -2),  (3, -3),  (4, -4),  (5, -5),  (6, -6),  (7, -7),   // NW
    ];

    let mut permutations = [[0u8; 64]; 64];
    let mut focus = 0;
    while focus < 64 {
        let mut i = 0;
        while i < 64 {
            // Rank and File are unsigned in C++, so stepping off either edge wraps past 7.
            let rank = (focus / 8) as i8 + OFFSETS[i].0;
            let file = (focus % 8) as i8 + OFFSETS[i].1;
            permutations[focus][i] = if rank < 0 || rank >= 8 || file < 0 || file >= 8 {
                SQ_NONE
            } else {
                (rank * 8 + file) as u8
            };
            i += 1;
        }
        focus += 1;
    }
    permutations
};

// C++ `enum PieceBit`: one bit per piece kind; pawns keep their color.
pub const PBIT_WHITE_PAWN: u8 = 0b0000_0001;
pub const PBIT_BLACK_PAWN: u8 = 0b0000_0010;
pub const PBIT_PAWN: u8 = 0b0000_0011;
pub const PBIT_KNIGHT: u8 = 0b0000_0100;
pub const PBIT_BISHOP: u8 = 0b0000_1000;
pub const PBIT_ROOK: u8 = 0b0001_0000;
pub const PBIT_QUEEN: u8 = 0b0010_0000;
pub const PBIT_KING: u8 = 0b0100_0000;
pub const PBIT_NONE: u8 = 0b1000_0000;

/// C++ `PieceToPieceBit`, indexed by piece (empty squares map to 0).
pub static PIECE_TO_PIECE_BIT: [u8; 16] = {
    let mut lut = [0u8; 16];
    lut[Piece::W_Pawn as usize] = PBIT_WHITE_PAWN;
    lut[Piece::B_Pawn as usize] = PBIT_BLACK_PAWN;
    lut[Piece::W_Knight as usize] = PBIT_KNIGHT;
    lut[Piece::B_Knight as usize] = PBIT_KNIGHT;
    lut[Piece::W_Bishop as usize] = PBIT_BISHOP;
    lut[Piece::B_Bishop as usize] = PBIT_BISHOP;
    lut[Piece::W_Rook as usize] = PBIT_ROOK;
    lut[Piece::B_Rook as usize] = PBIT_ROOK;
    lut[Piece::W_Queen as usize] = PBIT_QUEEN;
    lut[Piece::B_Queen as usize] = PBIT_QUEEN;
    lut[Piece::W_King as usize] = PBIT_KING;
    lut[Piece::B_King as usize] = PBIT_KING;
    lut
};

/// C++ `IncomingThreatsMask`: the pieces that threaten the focus square from each byte.
pub static INCOMING_THREATS_MASK: [u8; 64] = {
    // PBIT_KING removed due to no king threats
    const ORTH: u8 = PBIT_QUEEN | PBIT_ROOK;
    const DIAG: u8 = PBIT_QUEEN | PBIT_BISHOP;
    const ORTH_NEAR: u8 = PBIT_QUEEN | PBIT_ROOK;
    const WHTE_PAWN: u8 = PBIT_QUEEN | PBIT_BISHOP | PBIT_WHITE_PAWN;
    const BLCK_PAWN: u8 = PBIT_QUEEN | PBIT_BISHOP | PBIT_BLACK_PAWN;
    const N: u8 = PBIT_KNIGHT;

    #[rustfmt::skip]
    let mask = [
        N, ORTH_NEAR, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // N
        N, BLCK_PAWN, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // NE
        N, ORTH_NEAR, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // E
        N, WHTE_PAWN, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // SE
        N, ORTH_NEAR, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // S
        N, WHTE_PAWN, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // SW
        N, ORTH_NEAR, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // W
        N, BLCK_PAWN, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // NW
    ];
    mask
};

/// C++ `OutgoingThreatsMask`, indexed by piece: the ray-space bytes the piece attacks.
pub static OUTGOING_THREATS_MASK: [u64; 16] = {
    let mut mask = [0u64; 16];
    mask[Piece::W_Pawn as usize] =
        0b00000010_00000000_00000000_00000000_00000000_00000000_00000010_00000000;
    mask[Piece::B_Pawn as usize] =
        0b00000000_00000000_00000010_00000000_00000010_00000000_00000000_00000000;
    mask[Piece::W_Knight as usize] =
        0b00000001_00000001_00000001_00000001_00000001_00000001_00000001_00000001;
    mask[Piece::B_Knight as usize] =
        0b00000001_00000001_00000001_00000001_00000001_00000001_00000001_00000001;
    mask[Piece::W_Bishop as usize] =
        0b11111110_00000000_11111110_00000000_11111110_00000000_11111110_00000000;
    mask[Piece::B_Bishop as usize] =
        0b11111110_00000000_11111110_00000000_11111110_00000000_11111110_00000000;
    mask[Piece::W_Rook as usize] =
        0b00000000_11111110_00000000_11111110_00000000_11111110_00000000_11111110;
    mask[Piece::B_Rook as usize] =
        0b00000000_11111110_00000000_11111110_00000000_11111110_00000000_11111110;
    mask[Piece::W_Queen as usize] =
        0b11111110_11111110_11111110_11111110_11111110_11111110_11111110_11111110;
    mask[Piece::B_Queen as usize] =
        0b11111110_11111110_11111110_11111110_11111110_11111110_11111110_11111110;
    mask[Piece::W_King as usize] = 0; // excluded
    mask[Piece::B_King as usize] = 0; // excluded
    mask
};

/// C++ `SliderMask`: the sliders that see the focus square from each byte.
pub static SLIDER_MASK: [u8; 64] = {
    // PBIT_KING removed due to no king threats
    const ORTH: u8 = PBIT_QUEEN | PBIT_ROOK;
    const DIAG: u8 = PBIT_QUEEN | PBIT_BISHOP;
    const X: u8 = PBIT_NONE;

    #[rustfmt::skip]
    let mask = [
        X, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // N
        X, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // NE
        X, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // E
        X, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // SE
        X, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // S
        X, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // SW
        X, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH, ORTH,  // W
        X, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG, DIAG,  // NW
    ];
    mask
};

/// C++ `OutgoingInclusions`, indexed by attacker: the victims that make a threat feature.
pub static OUTGOING_INCLUSIONS: [u8; 16] = {
    const MINOR_ROOK: u8 = PBIT_PAWN | PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK;
    let mut lut = [0u8; 16];
    lut[Piece::W_Pawn as usize] = PBIT_KNIGHT | PBIT_ROOK;
    lut[Piece::B_Pawn as usize] = PBIT_KNIGHT | PBIT_ROOK;
    lut[Piece::W_Knight as usize] = MINOR_ROOK | PBIT_QUEEN;
    lut[Piece::B_Knight as usize] = MINOR_ROOK | PBIT_QUEEN;
    lut[Piece::W_Bishop as usize] = MINOR_ROOK;
    lut[Piece::B_Bishop as usize] = MINOR_ROOK;
    lut[Piece::W_Rook as usize] = MINOR_ROOK;
    lut[Piece::B_Rook as usize] = MINOR_ROOK;
    lut[Piece::W_Queen as usize] = MINOR_ROOK | PBIT_QUEEN;
    lut[Piece::B_Queen as usize] = MINOR_ROOK | PBIT_QUEEN;
    lut[Piece::W_King as usize] = PBIT_NONE;
    lut[Piece::B_King as usize] = PBIT_NONE;
    lut
};

/// C++ `IncomingInclusions`, indexed by victim: the attackers that make a threat feature.
pub static INCOMING_INCLUSIONS: [u8; 16] = {
    const PIECES: u8 = PBIT_KNIGHT | PBIT_BISHOP | PBIT_ROOK | PBIT_QUEEN;
    let mut lut = [0u8; 16];
    lut[Piece::W_Pawn as usize] = PIECES;
    lut[Piece::B_Pawn as usize] = PIECES;
    lut[Piece::W_Knight as usize] = PBIT_PAWN | PIECES;
    lut[Piece::B_Knight as usize] = PBIT_PAWN | PIECES;
    lut[Piece::W_Bishop as usize] = PIECES;
    lut[Piece::B_Bishop as usize] = PIECES;
    lut[Piece::W_Rook as usize] = PBIT_PAWN | PIECES;
    lut[Piece::B_Rook as usize] = PBIT_PAWN | PIECES;
    lut[Piece::W_Queen as usize] = PBIT_KNIGHT | PBIT_QUEEN;
    lut[Piece::B_Queen as usize] = PBIT_KNIGHT | PBIT_QUEEN;
    lut[Piece::W_King as usize] = PBIT_NONE;
    lut[Piece::B_King as usize] = PBIT_NONE;
    lut
};

// The `unsafe fn`s below need AVX-512 F, BW, VBMI and VBMI2 (their `# Safety` condition), which
// the cfg gate on this module guarantees at compile time.

/// # Safety
///
/// Needs AVX-512 F/BW/VBMI/VBMI2 (the module's cfg gate).
#[inline(always)]
pub unsafe fn non_zero(v: __m512i) -> u64 {
    _mm512_test_epi8_mask(v, v)
}

/// # Safety
///
/// Needs AVX-512 F/BW/VBMI/VBMI2 (the module's cfg gate).
#[inline(always)]
pub unsafe fn non_king(v: __m512i) -> u64 {
    non_zero(_mm512_and_si512(v, _mm512_set1_epi8(!PBIT_KING as i8)))
}

/// Swap the four rays pointing one way with the four pointing the opposite way.
#[inline(always)]
pub fn ray_flip(br: u64) -> u64 {
    br.rotate_left(32)
}

/// Fill bytes 0..6 of every ray that has a bit set past its knight byte.
#[inline(always)]
pub fn ray_fill(br: u64) -> u64 {
    let br = br.wrapping_add(0x7E7E_7E7E_7E7E_7E7E) & 0x8080_8080_8080_8080;
    br - (br >> 7)
}

/// # Safety
///
/// Needs AVX-512 F/BW/VBMI/VBMI2 (the module's cfg gate).
#[inline(always)]
pub unsafe fn rayspace_permutation_for(s: Square) -> __m512i {
    _mm512_loadu_si512(PERMUTATIONS[s as usize].as_ptr().cast())
}

/// The pieces of `board` (64 piece bytes) at the ray-space `squares`. `SQ_NONE` wraps to the
/// A1 byte, which `convert_pieces_to_pbit` then clears.
///
/// # Safety
///
/// Needs AVX-512 F/BW/VBMI/VBMI2 (the module's cfg gate).
#[inline(always)]
pub unsafe fn permute_board(squares: __m512i, board: __m512i) -> __m512i {
    _mm512_permutexvar_epi8(squares, board)
}

/// # Safety
///
/// Needs AVX-512 F/BW/VBMI/VBMI2 (the module's cfg gate).
#[inline(always)]
pub unsafe fn exclusion_mask(squares: __m512i, s: Square) -> u64 {
    _mm512_cmpneq_epi8_mask(squares, _mm512_set1_epi8(s as i8))
}

/// # Safety
///
/// Needs AVX-512 F/BW/VBMI/VBMI2 (the module's cfg gate).
#[inline(always)]
pub unsafe fn convert_pieces_to_pbit(squares: __m512i, pieces: __m512i) -> __m512i {
    let valid = _mm512_cmpneq_epi8_mask(squares, _mm512_set1_epi8(SQ_NONE as i8));
    _mm512_maskz_shuffle_epi8(
        valid,
        _mm512_broadcast_i32x4(_mm_loadu_si128(PIECE_TO_PIECE_BIT.as_ptr().cast())),
        pieces,
    )
}

/// The first occupied byte of each ray, and every occupied knight byte.
///
/// # Safety
///
/// Needs AVX-512 F/BW/VBMI/VBMI2 (the module's cfg gate).
#[inline(always)]
pub unsafe fn find_closest(pbit: __m512i) -> u64 {
    let occupied = non_zero(pbit);
    let o = occupied | 0x8181_8181_8181_8181;
    // Every occupied bit is set in o, so only bits cleared by the
    // subtraction can survive. This lets the mask use AND-NOT directly.
    occupied & !(o - 0x0303_0303_0303_0303)
}

/// # Safety
///
/// Needs AVX-512 F/BW/VBMI/VBMI2 (the module's cfg gate).
#[inline(always)]
pub unsafe fn outgoing_threats(pc: Piece, pbit: __m512i, closest: u64) -> u64 {
    OUTGOING_THREATS_MASK[pc as usize]
        & non_zero(_mm512_and_si512(
            pbit,
            _mm512_set1_epi8(OUTGOING_INCLUSIONS[pc as usize] as i8),
        ))
        & closest
}

/// # Safety
///
/// Needs AVX-512 F/BW/VBMI/VBMI2 (the module's cfg gate).
#[inline(always)]
pub unsafe fn incoming_threats(pc: Piece, pbit: __m512i, closest: u64) -> u64 {
    non_zero(_mm512_and_si512(
        _mm512_and_si512(
            pbit,
            _mm512_loadu_si512(INCOMING_THREATS_MASK.as_ptr().cast()),
        ),
        _mm512_set1_epi8(INCOMING_INCLUSIONS[pc as usize] as i8),
    )) & closest
}

/// # Safety
///
/// Needs AVX-512 F/BW/VBMI/VBMI2 (the module's cfg gate).
#[inline(always)]
pub unsafe fn find_sliders(pbit: __m512i, closest: u64) -> u64 {
    non_zero(_mm512_and_si512(
        pbit,
        _mm512_loadu_si512(SLIDER_MASK.as_ptr().cast()),
    )) & closest
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permutations_follow_the_rays() {
        // From e4 (28): N ray starts at e5, the NE knight byte is f6, SW is d2 (knight), d3, c2, b1.
        let e4 = &PERMUTATIONS[28];
        assert_eq!(e4[1], 36);
        assert_eq!(e4[8], 45);
        assert_eq!(&e4[40..44], &[11, 19, 10, 1]);
        assert_eq!(e4[44], SQ_NONE);
        // From a1 nothing lies south or west.
        assert!(PERMUTATIONS[0][32..56].iter().all(|&sq| sq == SQ_NONE));
    }

    #[test]
    fn ray_fill_marks_occupied_rays() {
        assert_eq!(ray_fill(0), 0);
        // Only knight bytes: no ray.
        assert_eq!(ray_fill(0x0101_0101_0101_0101), 0);
        assert_eq!(ray_fill(0x0000_0000_0000_8000), 0x0000_0000_0000_7F00);
        assert_eq!(ray_flip(0x0000_0000_0000_FF00), 0x0000_FF00_0000_0000);
    }
}
