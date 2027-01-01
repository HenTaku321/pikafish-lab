/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef POSITION_H_INCLUDED
#define POSITION_H_INCLUDED

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <deque>
#include <iosfwd>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "attacks.h"
#include "bitboard.h"
#include "misc.h"
#include "nnue/features/half_ka_v2_hm.h"
#include "types.h"

namespace Stockfish {

class TranspositionTable;
struct SharedHistories;

// StateInfo struct stores information needed to restore a Position object to
// its previous state when we retract a move. Whenever a move is made on the
// board (by calling Position::do_move), a StateInfo object must be passed.

struct StateInfo {

    // Copied when making a move
    Key   pawnKey;
    Key   minorPieceKey;
    Key   nonPawnKey[COLOR_NB];
    Value majorMaterial[COLOR_NB];
    i16   check10[COLOR_NB];
    int   rule60;
    int   pliesFromNull;
    // Effective no-capture plies for either side to move, independent of rule60.
    int   labNatural[COLOR_NB];
    bool  labClockAfterNull;

    // Not copied when making a move (will be recomputed anyhow)
    Key        key;
    Bitboard   checkersBB;
    StateInfo* previous;
    Bitboard   blockersForKing[COLOR_NB];
    Bitboard   pinners[COLOR_NB];
    Bitboard   checkSquares[PIECE_TYPE_NB];
    bool       needFullCheck;
    Piece      capturedPiece;
    Move       move;
};


// A list to keep track of the position states along the setup moves (from the
// start position to the position just before the search starts). Needed by
// 'draw by repetition' detection. Use a std::deque because pointers to
// elements are not invalidated upon list resizing.
using StateListPtr = std::unique_ptr<std::deque<StateInfo>>;

// This error should be used whenever a position is suspected to be unsupported
// by the engine. In particular positions that may cause hard errors like segmentation fault.
struct PositionSetError: std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Position class stores information regarding the board representation as
// pieces, side to move, hash keys, etc. Important methods are
// do_move() and undo_move(), used by the search to update node info when
// traversing the search tree.
class Position {
   public:
    static void init();

    Position()                           = default;
    Position(const Position&)            = delete;
    Position& operator=(const Position&) = delete;

    // FEN string input/output
    std::optional<PositionSetError> set(const std::string& fenStr, StateInfo* si);
    std::optional<PositionSetError> set(const Position& pos, StateInfo* si);
    std::string                     fen() const;

    // Position representation
    Bitboard pieces() const;  // All pieces
    template<typename... PieceTypes>
    Bitboard pieces(PieceTypes... pts) const;
    Bitboard pieces(Color c) const;
    template<typename... PieceTypes>
    Bitboard                            pieces(Color c, PieceTypes... pts) const;
    Piece                               piece_on(Square s) const;
    const std::array<Piece, SQUARE_NB>& piece_array() const;
    bool                                empty(Square s) const;
    template<PieceType Pt>
    int count(Color c) const;
    template<PieceType Pt>
    int    count() const;
    Square king_square(Color c) const;
    u64    mid_encoding(Color c) const;

    // Checking
    Bitboard checkers() const;
    Bitboard blockers_for_king(Color c) const;
    Bitboard check_squares(PieceType pt) const;
    Bitboard pinners(Color c) const;

    // Attacks to/from a given square
    Bitboard attackers_to(Square s) const;
    Bitboard attackers_to(Square s, Bitboard occupied) const;
    template<Color c>
    void     update_blockers() const;
    Bitboard checkers_to(Color c, Square s) const;
    Bitboard checkers_to(Color c, Square s, Bitboard occupied) const;
    template<PieceType Pt>
    Bitboard attacks_by(Color c) const;

    // Properties of moves
    bool  legal(Move m) const;
    bool  pseudo_legal(const Move m) const;
    bool  capture(Move m) const;
    bool  gives_check(Move m) const;
    Piece moved_piece(Move m) const;
    Piece captured_piece() const;

    // Doing and undoing moves
    void do_move(Move m, StateInfo& newSt, const TranspositionTable* tt);
    void do_move(Move                      m,
                 StateInfo&                newSt,
                 bool                      givesCheck,
                 Dirties&                  dirties,
                 const TranspositionTable* tt,
                 const SharedHistories*    worker);
    void undo_move(Move m);
    void do_null_move(StateInfo& newSt);
    void undo_null_move();

    // Static Exchange Evaluation
    bool see_ge(Move m, int threshold = 0) const;

    // Accessing hash keys
    Key key() const;
    // Optimistic upper bound on natural-clock progress by the match horizon.
    // This affects neither the rule judge nor the policy / repetition keys.
    void use_lab_deadline(bool enabled) { labDeadline = enabled; }
    void use_lab_runway(bool enabled) { labRunway = enabled; }
    void use_lab_fates(bool enabled) { labFates = enabled; }
    int lab_fate_stage() const {
        if (!labFates || !labNaturalClock || st->labClockAfterNull || gamePly >= 272)
            return -1;
        const int clock = std::max(st->labNatural[WHITE], st->labNatural[BLACK]);
        if (clock > LabNaturalLimit || clock > gamePly)
            return -1;
        if (gamePly < 84)
            return 0;
        if (gamePly <= 172)
            return 1;
        return gamePly - clock <= 172 ? 2 : 3;
    }
    // -9 is outside the quantized domain: no timing estimate after a null.
    int lab_runway() const {
        if (!labRunway || !labNaturalClock || st->labClockAfterNull)
            return -9;
        const int margin = 272 - gamePly - LabNaturalLimit + std::max(st->labNatural[WHITE], st->labNatural[BLACK]);
        return std::max(-8, std::min(64, margin));
    }
    bool lab_shortfall() const {
        return labDeadline && labNaturalClock && !st->labClockAfterNull
            && gamePly + LabNaturalLimit > 272 + std::max(st->labNatural[WHITE], st->labNatural[BLACK]);
    }
    Key search_key() const {
        Key salt = lab_shortfall() ? make_key(0x4C61624465616401ULL) : 0;
        if (labRunway)
            salt ^= make_key(0x4C616252756E0000ULL + u64(lab_runway() + 9));
        if (labFates)
            salt ^= make_key(0x4C61624661746500ULL + u64(lab_fate_stage() + 1));
        return key() ^ labSearchSalt ^ salt;
    }
    Key prefetch_key(Move m) const;
    Key pawn_key() const;
    Key minor_piece_key() const;
    Key defender_piece_key() const;
    Key non_pawn_key(Color c) const;

    // Other properties of the position
    Color side_to_move() const;
    int   game_ply() const;
    bool  rule_judge(Value& result, int ply = 0);
    int   rule60_count() const;
    void  use_lab_natural_clock(bool on) { labNaturalClock = on; }
    bool  uses_lab_natural_clock() const { return labNaturalClock; }
    void  use_lab_tension(bool on, int mode = 0) {
        labTensionSide = sideToMove;
        labSearchSalt = on ? make_key(0x4C61625400000000ULL + u64(mode & 24) + u64(sideToMove)) : 0;
    }
    bool  uses_lab_tension() const { return labSearchSalt != 0; }
    Color lab_tension_side() const { return labTensionSide; }
    int   lab_natural_count(Color turn) const { return st->labNatural[turn]; }
    int   draw_clock_headroom() const {
        return labNaturalClock && !st->labClockAfterNull
                 ? LabNaturalLimit - std::max(st->labNatural[WHITE], st->labNatural[BLACK])
                 : 120 - st->rule60;
    }
    u16   chased(Color c);
    Value major_material(Color c) const;
    Value major_material() const;

    // Position consistency check, for debugging
    bool                            pos_is_ok() const;
    std::optional<PositionSetError> flip();

    StateInfo* state() const;

    void put_piece(Piece pc, Square s, DirtyThreats* const dts = nullptr);
    void remove_piece(Square s, DirtyThreats* const dts = nullptr);
    void swap_piece(Square s, Piece pc, DirtyThreats* const dts = nullptr);

   private:
    // Initialization helpers (used while setting up a position)
    void set_state() const;
    void set_check_info() const;

    // Other helpers
    template<bool ComputeRay = true>
    void update_piece_threats(Piece pc, bool putPiece, Square s, DirtyThreats* const dts);
    void move_piece(Square from, Square to, DirtyThreats* const dts = nullptr);
    std::pair<Piece, int> do_move(Move m);
    void                  undo_move(Move m, Piece captured, int id = 0);
    Value                 detect_chases(int d, int ply = 0);
    bool                  chase_legal(Move m) const;
    template<bool AfterMove = false>
    Key adjust_key60(Key k) const;

    // Data members
    std::array<Piece, SQUARE_NB>        board;
    std::array<Bitboard, PIECE_TYPE_NB> byTypeBB;
    std::array<Bitboard, COLOR_NB>      byColorBB;

    int        pieceCount[PIECE_NB];
    u64        midEncoding[COLOR_NB];
    StateInfo* st;
    int        gamePly;
    Color      sideToMove;
    bool       labNaturalClock;
    bool       labDeadline;
    bool       labRunway;
    bool       labFates;
    Color      labTensionSide;
    // Only the search TT uses this key; repetition and policy seeding do not.
    Key        labSearchSalt;
    static constexpr int LabNaturalLimit = 100;

    // Bloom filter for fast repetition filtering
    BloomFilter filter;

    // Board for chasing detection
    int idBoard[SQUARE_NB];

    Dirties scratchDirties;
};

std::ostream& operator<<(std::ostream& os, const Position& pos);

inline Color Position::side_to_move() const { return sideToMove; }

inline Piece Position::piece_on(Square s) const {
    assert(is_ok(s));
    return board[s];
}

inline const std::array<Piece, SQUARE_NB>& Position::piece_array() const { return board; }

inline bool Position::empty(Square s) const { return piece_on(s) == NO_PIECE; }

inline Piece Position::moved_piece(Move m) const { return piece_on(m.from_sq()); }

inline Bitboard Position::pieces() const { return byTypeBB[ALL_PIECES]; }

template<typename... PieceTypes>
inline Bitboard Position::pieces(PieceTypes... pts) const {
    return (byTypeBB[pts] | ...);
}

inline Bitboard Position::pieces(Color c) const { return byColorBB[c]; }

template<typename... PieceTypes>
inline Bitboard Position::pieces(Color c, PieceTypes... pts) const {
    return pieces(c) & pieces(pts...);
}

template<PieceType Pt>
inline int Position::count(Color c) const {
    return pieceCount[make_piece(c, Pt)];
}

template<PieceType Pt>
inline int Position::count() const {
    return count<Pt>(WHITE) + count<Pt>(BLACK);
}

inline Square Position::king_square(Color c) const {
    return c == WHITE ? lsb(u64(pieces(KING))) : Square(64 + lsb(u64(pieces(KING) >> 64)));
}

inline u64 Position::mid_encoding(Color c) const { return midEncoding[c]; }

inline Bitboard Position::attackers_to(Square s) const { return attackers_to(s, pieces()); }

inline Bitboard Position::checkers_to(Color c, Square s) const {
    return checkers_to(c, s, pieces());
}

template<PieceType Pt>
inline Bitboard Position::attacks_by(Color c) const {

    Bitboard threats   = 0;
    Bitboard attackers = pieces(c, Pt);
    while (attackers)
        if (Pt == PAWN)
            threats |= Attacks::attacks_bb(PAWN, pop_lsb(attackers), c);
        else
            threats |= Attacks::attacks_bb(Pt, pop_lsb(attackers), pieces());
    return threats;
}

inline Bitboard Position::checkers() const { return st->checkersBB; }

inline Bitboard Position::blockers_for_king(Color c) const { return st->blockersForKing[c]; }

inline Bitboard Position::pinners(Color c) const { return st->pinners[c]; }

inline Bitboard Position::check_squares(PieceType pt) const { return st->checkSquares[pt]; }

inline Key Position::key() const { return adjust_key60(st->key); }

template<bool AfterMove>
inline Key Position::adjust_key60(Key k) const {
    Key key = (st->rule60 < (14 - AfterMove) ? k : k ^ make_key((st->rule60 - (14 - AfterMove)) / 8))
            ^ (filter[k] ? make_key(14) : 0);
    // Near the lab limit, distinguish TT entries with different clock histories.
    if (labNaturalClock && std::max(st->labNatural[WHITE], st->labNatural[BLACK]) >= LabNaturalLimit - 24)
    {
        const u64 clocks = (u64(st->labNatural[WHITE]) << 32) | (u64(st->labNatural[BLACK]) << 8);
        const int checks = std::min<int>(st->check10[WHITE], 10)
                         + 11 * std::min<int>(st->check10[BLACK], 10) + 121 * st->labClockAfterNull;
        key ^= make_key(clocks + checks + 1024);
    }
    return key;
}

inline Key Position::pawn_key() const { return st->pawnKey; }

inline Key Position::minor_piece_key() const { return st->minorPieceKey; }

inline Key Position::non_pawn_key(Color c) const { return st->nonPawnKey[c]; }

inline Value Position::major_material(Color c) const { return st->majorMaterial[c]; }

inline Value Position::major_material() const {
    return major_material(WHITE) + major_material(BLACK);
}

inline int Position::game_ply() const { return gamePly; }

inline int Position::rule60_count() const { return st->rule60; }

inline bool Position::capture(Move m) const {
    assert(m.is_ok());
    return !empty(m.to_sq());
}

inline Piece Position::captured_piece() const { return st->capturedPiece; }

inline void Position::put_piece(Piece pc, Square s, DirtyThreats* const dts) {

    board[s] = pc;
    byTypeBB[ALL_PIECES] |= byTypeBB[type_of(pc)] |= s;
    byColorBB[color_of(pc)] |= s;
    pieceCount[pc]++;
    pieceCount[make_piece(color_of(pc), ALL_PIECES)]++;
    midEncoding[color_of(pc)] += Eval::NNUE::Features::HalfKAv2_hm::MidMirrorEncoding[pc][s];

    if (dts)
        update_piece_threats(pc, true, s, dts);
}

inline void Position::remove_piece(Square s, DirtyThreats* const dts) {

    Piece pc = board[s];

    if (dts)
        update_piece_threats(pc, false, s, dts);

    byTypeBB[ALL_PIECES] ^= s;
    byTypeBB[type_of(pc)] ^= s;
    byColorBB[color_of(pc)] ^= s;
    board[s] = NO_PIECE;
    pieceCount[pc]--;
    pieceCount[make_piece(color_of(pc), ALL_PIECES)]--;
    midEncoding[color_of(pc)] -= Eval::NNUE::Features::HalfKAv2_hm::MidMirrorEncoding[pc][s];
}

inline void Position::move_piece(Square from, Square to, DirtyThreats* const dts) {

    Piece    pc     = board[from];
    Bitboard fromTo = from | to;

    if (dts)
        update_piece_threats(pc, false, from, dts);

    byTypeBB[ALL_PIECES] ^= fromTo;
    byTypeBB[type_of(pc)] ^= fromTo;
    byColorBB[color_of(pc)] ^= fromTo;
    board[from] = NO_PIECE;
    board[to]   = pc;
    midEncoding[color_of(pc)] -= Eval::NNUE::Features::HalfKAv2_hm::MidMirrorEncoding[pc][from];
    midEncoding[color_of(pc)] += Eval::NNUE::Features::HalfKAv2_hm::MidMirrorEncoding[pc][to];

    if (dts)
        update_piece_threats(pc, true, to, dts);
}

inline void Position::swap_piece(Square s, Piece pc, DirtyThreats* const dts) {
    Piece old = board[s];

    remove_piece(s);

    if (dts)
        update_piece_threats<false>(old, false, s, dts);

    put_piece(pc, s);

    if (dts)
        update_piece_threats<false>(pc, true, s, dts);
}

inline void Position::do_move(Move m, StateInfo& newSt, const TranspositionTable* tt = nullptr) {
    new (&scratchDirties.dirtyThreats) DirtyThreats;
    do_move(m, newSt, gives_check(m), scratchDirties, tt, nullptr);
}

inline StateInfo* Position::state() const { return st; }

inline std::optional<PositionSetError> Position::set(const Position& pos, StateInfo* si) {

    auto err = set(pos.fen(), si);

    // Special cares for bloom filter
    std::memcpy(&filter, &pos.filter, sizeof(BloomFilter));

    return err;
}

}  // namespace Stockfish

#endif  // #ifndef POSITION_H_INCLUDED
