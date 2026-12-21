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

//! Zobrist keys - Rust port of Stockfish's zobrist.h

use crate::types::*;

/// constexpr-generated Zobrist constants
pub struct Keys {
    pub psq: [[Key; SQUARE_NB]; PIECE_NB],
    pub enpassant: [Key; FILE_NB],
    pub castling: [Key; CASTLING_RIGHT_NB],
}

impl Keys {
    /// Safe piece-square Zobrist key (`Piece` < `PIECE_NB`, `Square` < `SQUARE_NB`).
    #[inline(always)]
    pub const fn psq(&self, piece: Piece, sq: Square) -> Key {
        self.psq[piece as usize][sq as usize]
    }

    /// Unchecked [`material`].
    ///
    /// # Safety
    ///
    /// `piece < PIECE_NB` and `count < SQUARE_NB - 8` (a piece count, at most 10).
    #[inline(always)]
    pub unsafe fn material_unchecked(&self, piece: usize, count: usize) -> Key {
        debug_assert!(piece < PIECE_NB);
        debug_assert!(8 + count < SQUARE_NB);
        // SAFETY: bounds are the caller's contract (see above).
        unsafe { *self.psq.get_unchecked(piece).get_unchecked(8 + count) }
    }

    /// Safe en-passant Zobrist key (`File` < `FILE_NB`).
    #[inline(always)]
    pub const fn enpassant(&self, file: File) -> Key {
        self.enpassant[file as usize]
    }

    /// Safe castling-rights Zobrist key (`rights.bits()` is 4 bits, `< CASTLING_RIGHT_NB`).
    #[inline(always)]
    pub const fn castling(&self, rights: CastlingRights) -> Key {
        self.castling[(rights.bits() & 0xF) as usize]
    }
}

/// C++ `Zobrist::generate_keys`: the `PRNG(1070372)`
/// sequence, shifted left by one to leave the least significant bit to the side to move.
const fn generate_keys() -> Keys {
    let mut k = Keys {
        psq: [[0; SQUARE_NB]; PIECE_NB],
        enpassant: [0; FILE_NB],
        castling: [0; CASTLING_RIGHT_NB],
    };
    let mut s: u64 = 1_070_372;
    // `PRNG::rand64`
    const fn next(s: &mut u64) -> Key {
        *s ^= *s >> 12;
        *s ^= *s << 25;
        *s ^= *s >> 27;
        s.wrapping_mul(2_685_821_657_736_338_717)
    }
    const PIECES: [Piece; 12] = [
        Piece::W_Pawn,
        Piece::W_Knight,
        Piece::W_Bishop,
        Piece::W_Rook,
        Piece::W_Queen,
        Piece::W_King,
        Piece::B_Pawn,
        Piece::B_Knight,
        Piece::B_Bishop,
        Piece::B_Rook,
        Piece::B_Queen,
        Piece::B_King,
    ];
    let mut p = 0;
    while p < PIECES.len() {
        let mut sq = 0;
        while sq < SQUARE_NB {
            k.psq[PIECES[p] as usize][sq] = next(&mut s) << 1;
            sq += 1;
        }
        p += 1;
    }
    // Pawns on these squares will promote: keep the impossible placements zero
    let mut f = 0;
    while f < FILE_NB {
        k.psq[Piece::W_Pawn as usize][Square::SQ_A8 as usize + f] = 0;
        k.psq[Piece::B_Pawn as usize][Square::SQ_A1 as usize + f] = 0;
        f += 1;
    }
    let mut f = 0;
    while f < FILE_NB {
        k.enpassant[f] = next(&mut s) << 1;
        f += 1;
    }
    let mut cr = 0;
    while cr < CASTLING_RIGHT_NB {
        k.castling[cr] = next(&mut s) << 1;
        cr += 1;
    }
    k
}

pub static KEYS: Keys = generate_keys();

/// The material key component of the `count`-th piece (from zero) of type `piece`.
pub const fn material(piece: Piece, count: usize) -> Key {
    KEYS.psq[piece as usize][8 + count]
}
