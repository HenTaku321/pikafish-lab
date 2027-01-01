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

#include "search.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <utility>

#include "evaluate.h"
#include "lab_policy.h"
#include "history.h"
#include "misc.h"
#include "movegen.h"
#include "movepick.h"
#include "nnue/network.h"
#include "nnue/nnue_accumulator.h"
#include "position.h"
#include "thread.h"
#include "timeman.h"
#include "tt.h"
#include "types.h"
#include "uci.h"
#include "ucioption.h"

namespace Stockfish {

inline int lmr_divisor(int depth) {
    int d = std::min(depth, 16);
    return 3000 + 7 * (d - 8) * (d - 8);
}

using namespace Search;

namespace {

constexpr u64 NODES_LIMIT_OUTPUT = 10'000'000;

// Distinct empty landing points across the river, with a second vote for
// coordinated access. For quiet moves the cannon slides just like a rook.
int invasion_space(const Position& pos, Color us) {
    const Bitboard landing = HalfBB[~us] & ~pos.pieces() & ~pos.attacks_by<PAWN>(~us);
    Bitboard pieces = pos.pieces(us, ROOK, CANNON, KNIGHT);
    Bitboard once = 0, twice = 0;
    while (pieces)
    {
        const Square s = pop_lsb(pieces);
        const PieceType pt = type_of(pos.piece_on(s)) == KNIGHT ? KNIGHT : ROOK;
        const Bitboard reach = Attacks::attacks_bb(pt, s, pos.pieces()) & landing;
        twice |= once & reach;
        once |= reach;
    }
    return std::min(24, popcount(once) + popcount(twice));
}
constexpr Value LAB_ROOT_LMR_MARGIN = 32;  // Internal units, not displayed centipawns.
constexpr Value LAB_TENSION_FULL = 3 * KnightValue;
constexpr Key LAB_QCHECK_KEY = 0x26de5b336a8173dfULL;
constexpr Key LAB_SCARCE_KEY = 0x75db7f429c3b1e06ULL;

// The two moves come from a completed principal variation. A quiet first
// move vacates one square and can itself be captured on its destination.
bool early_capture(const Position& pos, const RootPVMoves& pv) {
    const Square reply = pv[1].to_sq();
    return pos.capture(pv[0]) || reply == pv[0].to_sq()
        || (reply != pv[0].from_sq() && !pos.empty(reply));
}

// Return 2 for a fork, 1 for a lower-value attacker gaining contact, 0 otherwise.
// This is a quiet, legal move on the parent. Occupancy must change for horse
// legs, cannon screens and rook rays. A continuing attack alone is not new.
int quiet_threat(const Position& pos, Move move, Color us, PieceType pt) {
    if (pt != ROOK && pt != KNIGHT && pt != CANNON && pt != PAWN)
        return 0;
    const Square from = move.from_sq(), to = move.to_sq();
    if ((HalfBB[us] & from) && (HalfBB[~us] & to))
        return 0;  // Never stack this restoration on river entry initiative.
    const Bitboard enemy = pos.pieces(~us, ROOK, KNIGHT, CANNON);
    auto targets = [&](Square square, Bitboard occupied) {
        return enemy & (pt == PAWN ? Attacks::attacks_bb(pt, square, us)
                                    : Attacks::attacks_bb(pt, square, occupied));
    };
    const Bitboard after = targets(to, pos.pieces() ^ from ^ to);
    if (!after)
        return 0;
    const Bitboard fresh = after & ~targets(from, pos.pieces());
    if (!fresh || !pos.see_ge(move, 0))
        return 0;
    if (more_than_one(after))
        return 2;
    return pt == PAWN || (pt != ROOK && (fresh & pos.pieces(~us, ROOK)));
}

// A stationary major can acquire contact when a ray, screen or horse leg
// changes. This is reachability, not a prediction of the opponent's reply.
bool opens_contact(const Position& pos, Move move, Color us, PieceType pt) {
    const Square from = move.from_sq(), to = move.to_sq();
    if ((pt == ROOK || pt == KNIGHT || pt == CANNON || pt == PAWN)
        && (HalfBB[us] & from) && (HalfBB[~us] & to))
        return false;
    const Bitboard enemy = pos.pieces(~us, ROOK, KNIGHT, CANNON);
    const Bitboard occupied = pos.pieces();
    const Bitboard next = occupied ^ from ^ to;
    Bitboard stationary = pos.pieces(us, ROOK, KNIGHT, CANNON) & ~square_bb(from);
    while (stationary)
    {
        const Square s = pop_lsb(stationary);
        const PieceType kind = type_of(pos.piece_on(s));
        const Bitboard fresh = enemy & Attacks::attacks_bb(kind, s, next)
                             & ~Attacks::attacks_bb(kind, s, occupied);
        if (fresh)
            // The moving piece must be SEE-safe, and must not already meet
            // the independent quiet-threat mechanism.
            return pos.see_ge(move, 0) && !quiet_threat(pos, move, us, pt);
    }
    return false;
}

constexpr int SEARCHEDLIST_CAPACITY = 32;
using SearchedList                  = ValueList<Move, SEARCHEDLIST_CAPACITY>;

// Reductions lookup table indexed by depth or move number.
const std::array<int, MAX_PLY + 10> reductions = [] {
    std::array<int, MAX_PLY + 10> table{};
    for (usize i = 1; i < table.size(); ++i)
        table[i] = int(1713 / 128.0 * std::log(i));
    return table;
}();

// (*Scalers):
// The values with Scaler asterisks have proven non-linear scaling.
// They are optimized to time controls of 180 + 1.8 and longer,
// so changing them or adding conditions that are similar requires
// tests at these types of time controls.

// (*Scaler) All tuned parameters at time controls shorter than
// optimized for require verifications at longer time controls.

int correction_value(const Worker& w, const Position& pos, const Stack* const ss) {
    const Color us     = pos.side_to_move();
    const auto  m      = (ss - 1)->currentMove;
    const auto& shared = w.sharedHistory;
    const int   pcv    = shared.pawn_correction_entry(pos)[us].pawn;
    const int   micv   = shared.minor_piece_correction_entry(pos)[us].minor;
    const int   wnpcv  = shared.nonpawn_correction_entry<WHITE>(pos)[us].nonPawnWhite;
    const int   bnpcv  = shared.nonpawn_correction_entry<BLACK>(pos)[us].nonPawnBlack;
    const int   cntcv =
      m.is_ok()
        ? 8006
              * ((*(ss - 2)->continuationCorrectionHistory)[pos.piece_on(m.to_sq())][m.to_sq()]
                 + (*(ss - 4)->continuationCorrectionHistory)[pos.piece_on(m.to_sq())][m.to_sq()])
            + 6403 * (*(ss - 6)->continuationCorrectionHistory)[pos.piece_on(m.to_sq())][m.to_sq()]
        : 90287;

    return 4136 * pcv + 3448 * micv + 7512 * (wnpcv + bnpcv) + cntcv;
}

// Add correctionHistory value to raw staticEval and guarantee evaluation
// does not hit the mate range.
Value to_corrected_static_eval(const Value v, const int cv) {
    return std::clamp(v + cv / 131072, VALUE_MATED_IN_MAX_PLY + 1, VALUE_MATE_IN_MAX_PLY - 1);
}

void update_correction_history(const Position& pos,
                               Stack* const    ss,
                               Search::Worker& workerThread,
                               const int       bonus) {
    const Move  m  = (ss - 1)->currentMove;
    const Color us = pos.side_to_move();

    constexpr int nonPawnWeight = 125;
    auto&         shared        = workerThread.sharedHistory;

    shared.pawn_correction_entry(pos)[us].pawn << bonus;
    shared.minor_piece_correction_entry(pos)[us].minor << bonus * 146 / 128;
    shared.nonpawn_correction_entry<WHITE>(pos)[us].nonPawnWhite << bonus * nonPawnWeight / 128;
    shared.nonpawn_correction_entry<BLACK>(pos)[us].nonPawnBlack << bonus * nonPawnWeight / 128;

    if (m.is_ok())
    {
        const Square to = m.to_sq();
        const Piece  pc = pos.piece_on(to);
        (*(ss - 2)->continuationCorrectionHistory)[pc][to] << bonus * 131 / 128;
        (*(ss - 4)->continuationCorrectionHistory)[pc][to] << bonus * 63 / 128;
        (*(ss - 6)->continuationCorrectionHistory)[pc][to] << bonus * 35 / 128;
    }
}

// Add a small random component to draw evaluations to avoid 3-fold blindness
Value value_draw(usize nodes) { return VALUE_DRAW - 1 + Value(nodes & 0x2); }
Value value_to_tt(Value v, int ply);
Value value_from_tt(Value v, int ply, int drawHeadroom);
void  update_continuation_histories(Stack* ss, Piece pc, Square to, int bonus);
void  update_quiet_histories(
  const Position& pos, Stack* ss, Search::Worker& workerThread, Move move, int bonus);
void update_all_stats(const Position& pos,
                      Stack*          ss,
                      Search::Worker& workerThread,
                      Move            bestMove,
                      Square          prevSq,
                      SearchedList&   quietsSearched,
                      SearchedList&   capturesSearched,
                      Depth           depth,
                      Move            ttMove,
                      bool            PvNode);

// Detect shuffling moves in order to limit search explosions. This code was
// added in #6447 as non-regression, and so its parameters should not be tuned.
bool is_shuffling(Move move, Stack* const ss, const Position& pos) {
    if (pos.capture(move) || pos.rule60_count() < 10)
        return false;
    if (pos.state()->pliesFromNull < 6 || ss->ply < 20)
        return false;
    return move.from_sq() == (ss - 2)->currentMove.to_sq()
        && (ss - 2)->currentMove.from_sq() == (ss - 4)->currentMove.to_sq();
}

}  // namespace

Search::Worker::Worker(SharedState&                   sharedState,
                       std::unique_ptr<SearchManager> sm,
                       usize                          threadId,
                       usize                          numaThreadId,
                       usize                          numaTotalThreads,
                       NumaReplicatedAccessToken      token) :
    // Unpack the SharedState struct into member variables
    sharedHistory(sharedState.sharedHistories.at(token.get_numa_index())),
    continuationHistory(sharedHistory.continuationHistory()),
    threadIdx(threadId),
    numaThreadIdx(numaThreadId),
    numaTotal(numaTotalThreads),
    numaAccessToken(token),
    manager(std::move(sm)),
    options(sharedState.options),
    threads(sharedState.threads),
    tt(sharedState.tt),
    network(sharedState.network),
    refreshTable(network[token]) {
    clear();
}

void Search::Worker::ensure_network_replicated() {
    // Access once to force lazy initialization, avoiding initialization during search
    (void) (network[numaAccessToken]);
}

void Search::Worker::start_searching() {

    accumulatorStack.reset();
    rootPos.use_lab_natural_clock(int(options["LabNaturalClock"]) != 0);
    labFocus = int(options["LabFocus"]);
    rootPos.use_lab_tension(int(options["LabTension"]) != 0, labFocus);
    labQuietChecks = {int(options["LabQuietChecks"]) != 0, 0, 0};
    labEndgame = int(options["LabPractical"]) == 3 && Lab::major_count(rootPos) <= 4;
    labReturn.start(rootPos, std::string(options["LabReturn"]));
    labRegret.parse(std::string(options["LabRegret"]));
    labRegret.active = labRegret.enabled && limits.depth == 17 && int(options["MultiPV"]) == 2
                    && rootMoves.size() >= 2 && int(options["LabFullRootDepth"])
                    && rootPos.uses_lab_tension() && rootPos.uses_lab_natural_clock()
                    && !labFocus && !labReturn.active && !int(options["LabFrontier"])
                    && !int(options["LabReply"]) && !int(options["LabOpenContact"]);
    labDeadline = {};
    labDeadline.active = int(options["LabDeadline"]) && limits.depth == 17
                      && int(options["MultiPV"]) == 2 && rootMoves.size() >= 2
                      && int(options["LabFullRootDepth"]) && rootPos.uses_lab_natural_clock()
                      && rootPos.uses_lab_tension() && !labFocus && !labReturn.active
                      && !labRegret.enabled && !int(options["LabWitness"])
                      && !int(options["LabFrontier"]) && !int(options["LabReply"])
                      && !int(options["LabOpenContact"]) && !int(options["LabConditional"])
                      && 155 <= rootPos.game_ply() && rootPos.game_ply() < 272;
    rootPos.use_lab_deadline(labDeadline.active);
    labConditional = {};
    const bool canForecast = limits.depth == 17
                         && int(options["MultiPV"]) == 2 && rootMoves.size() >= 2
                         && threads.num_threads() == 1 && int(options["Hash"]) == 16
                         && !limits.use_time_management() && !limits.movetime && !limits.nodes
                         && !limits.mate && !limits.ponderMode && !limits.infinite
                         && int(options["LabFullRootDepth"]) && rootPos.uses_lab_natural_clock()
                         && rootPos.uses_lab_tension() && !labFocus && !labReturn.active
                         && !labRegret.enabled && !int(options["LabWitness"])
                         && !int(options["LabFrontier"]) && !int(options["LabReply"])
                         && !int(options["LabOpenContact"]) && !int(options["LabPractical"])
                         && !int(options["LabQuietChecks"]);
    labConditional.active = canForecast && int(options["LabConditional"]);
    labRelay = {};
    labRelay.active = canForecast && int(options["LabRelay"]) && !labConditional.active
                   && !int(options["LabHorizon"]) && !int(options["LabRunway"])
                   && !int(options["LabDeadline"]) && !int(options["LabCanopy"])
                   && rootPos.game_ply() < 155 && Lab::major_count(rootPos) >= 5;
    labCanopy = {};
    labCanopy.active = canForecast && int(options["LabCanopy"]) && !labConditional.active
                    && !int(options["LabRunway"]) && !int(options["LabDeadline"])
                    && !int(options["LabHorizon"]);
    labRunway = {};
    labRunway.active = canForecast && int(options["LabRunway"]) && !labConditional.active
                    && !int(options["LabHorizon"]) && !int(options["LabDeadline"])
                    && rootPos.game_ply() < 272;
    labFates = {};
    if (canForecast && !labConditional.active && !int(options["LabHorizon"])
        && !int(options["LabDeadline"]) && !int(options["LabRunway"]) && !int(options["LabRelay"])
        && !int(options["LabCanopy"]) && !int(options["LabConsent"])
        && !int(options["LabCapital"]) && !int(options["LabSettlement"])
        && !int(options["LabScarce"]) && !int(options["LabEncore"]) && !int(options["LabLagged"])
        && !int(options["LabLattice"]) && rootPos.game_ply() < 272)
        labFates.parse(std::string(options["LabFates"]));
    rootPos.use_lab_fates(labFates.active);
    labLattice = {};
    labLattice.active = canForecast && int(options["LabLattice"]) && !labConditional.active
                     && !int(options["LabHorizon"]) && !int(options["LabDeadline"])
                     && !int(options["LabRunway"]) && !int(options["LabRelay"])
                     && !int(options["LabCanopy"]) && !int(options["LabConsent"])
                     && !int(options["LabCapital"]) && !int(options["LabSettlement"])
                     && !int(options["LabScarce"]) && !int(options["LabEncore"])
                     && !int(options["LabLagged"]);
    labLagged = Lagged{};
    if (canForecast && int(options["LabLagged"]) && !labConditional.active
        && !int(options["LabHorizon"]) && !int(options["LabDeadline"])
        && !int(options["LabRunway"]) && !int(options["LabRelay"])
        && !int(options["LabCanopy"]) && !int(options["LabConsent"])
        && !int(options["LabCapital"]) && !int(options["LabSettlement"])
        && !int(options["LabScarce"]) && !int(options["LabEncore"]))
        labLagged.bank = std::make_unique<Lagged::Bank>();
    labEncore = {};
    labEncore.active = canForecast && int(options["LabEncore"]) && !labConditional.active
                    && !int(options["LabHorizon"]) && !int(options["LabDeadline"])
                    && !int(options["LabRunway"]) && !int(options["LabRelay"])
                    && !int(options["LabCanopy"]) && !int(options["LabConsent"])
                    && !int(options["LabCapital"]) && !int(options["LabSettlement"])
                    && !int(options["LabScarce"]);
    labScarce = {};
    labScarce.active = canForecast && int(options["LabScarce"]) && !labConditional.active
                    && !int(options["LabHorizon"]) && !int(options["LabDeadline"])
                    && !int(options["LabRunway"]) && !int(options["LabRelay"])
                    && !int(options["LabCanopy"]) && !int(options["LabConsent"])
                    && !int(options["LabCapital"]) && !int(options["LabSettlement"]);
    labScarce.start = rootPos.game_ply();
    labSettlement = {};
    labSettlement.active = canForecast && int(options["LabSettlement"]) && !labConditional.active
                        && !int(options["LabHorizon"]) && !int(options["LabDeadline"])
                        && !int(options["LabRunway"]) && !int(options["LabRelay"])
                        && !int(options["LabCanopy"]) && !int(options["LabConsent"])
                        && !int(options["LabCapital"]);
    labCapital = {};
    labCapital.active = canForecast && int(options["LabCapital"]) && !labConditional.active
                     && !int(options["LabHorizon"]) && !int(options["LabDeadline"])
                     && !int(options["LabRunway"]) && !int(options["LabRelay"])
                     && !int(options["LabCanopy"]) && !int(options["LabConsent"])
                     && rootPos.game_ply() < 272;
    if (labCapital.active)
    {
        labCapital.pawns = rootPos.count<PAWN>(rootPos.side_to_move());
        labCapital.rooks = rootPos.count<ROOK>();
        labCapital.majors = Lab::major_count(rootPos);
    }
    // Both models need the same clock domain for regular and quiescence TT entries.
    // They are mutually exclusive and changing either option clears the table.
    rootPos.use_lab_runway(labRunway.active || labCapital.active);
    if (labRunway.active)
    {
        labRunway.home = invasion_space(rootPos, rootPos.side_to_move());
        labRunway.away = invasion_space(rootPos, ~rootPos.side_to_move());
    }
    labHorizon = {};
    labHorizon.active = canForecast && int(options["LabHorizon"]) && int(options["LabDeadline"])
                     && !labConditional.active && rootPos.game_ply() < 155
                     && Lab::major_count(rootPos) >= 5;
    labWitness = {};
    labWitness.active = int(options["LabWitness"]) && limits.depth == 17
                     && int(options["MultiPV"]) == 2 && rootMoves.size() >= 2
                     && int(options["LabFullRootDepth"]) && rootPos.uses_lab_natural_clock()
                     && rootPos.uses_lab_tension() && !labFocus && !labReturn.active
                     && !labRegret.enabled && !int(options["LabFrontier"])
                     && !int(options["LabReply"]) && !int(options["LabOpenContact"]);
    labFrontier = {};
    labFrontier.active = int(options["LabFrontier"]) && limits.depth == 17
                      && int(options["MultiPV"]) == 2 && rootMoves.size() >= 2
                      && int(options["LabFullRootDepth"]) && !labFocus && !labReturn.active
                      && !int(options["LabReply"]) && !int(options["LabOpenContact"]);
    labReply = {};
    labReply.active = int(options["LabReply"]) && limits.depth == 17
                   && int(options["MultiPV"]) == 2 && rootMoves.size() >= 2
                   && int(options["LabFullRootDepth"]) && rootPos.uses_lab_natural_clock()
                   && rootPos.uses_lab_tension() && !labFocus && !labReturn.active
                   && !rootPos.checkers() && rootPos.game_ply() < 172 && Lab::major_count(rootPos) > 4;
    labRestored = 0;
    labRing = labEscort = 0;
    labRival = {};
    labThreat = {};
    labOpenContact = {};
    labReserve = {};
    if (labFocus & 256)
    {
        labReserve.ply    = rootPos.game_ply();
        labReserve.majors = Lab::major_count(rootPos);
        if (rootPos.uses_lab_natural_clock() && rootPos.uses_lab_tension()
            && int(options["MultiPV"]) == 2 && rootMoves.size() >= 2
            && labReserve.ply >= 160 && labReserve.majors <= 4
            && std::min(rootPos.lab_natural_count(WHITE), rootPos.lab_natural_count(BLACK)) >= 24)
            labReserve.pieces = popcount(rootPos.pieces());
    }
    labTrade = {};
    if (labFocus & 512)
    {
        for (Color c : {WHITE, BLACK})
        {
            labTrade.material[c] = rootPos.major_material(c);
            labTrade.rooks[c]    = rootPos.count<ROOK>(c);
            labTrade.knights[c]  = rootPos.count<KNIGHT>(c);
            labTrade.cannons[c]  = rootPos.count<CANNON>(c);
        }
        labTrade.active = rootPos.uses_lab_tension() && int(options["MultiPV"]) == 2
                       && rootMoves.size() >= 2
                       && std::min(labTrade.material[WHITE], labTrade.material[BLACK])
                            >= RookValue + LAB_TENSION_FULL;
    }
    labBreach = {};
    if (labFocus & 1024)
    {
        for (Color c : {WHITE, BLACK})
            labBreach.guards[c] = rootPos.count<ADVISOR>(c) + rootPos.count<BISHOP>(c);
        labBreach.majors    = Lab::major_count(rootPos);
        labBreach.attackers = popcount(rootPos.pieces(rootPos.side_to_move(), ROOK, KNIGHT, CANNON));
        labBreach.active = rootPos.uses_lab_tension() && int(options["MultiPV"]) == 2
                        && rootMoves.size() >= 2 && labBreach.majors > 4 && labBreach.attackers >= 3
                        && labBreach.guards[WHITE] == 4 && labBreach.guards[BLACK] == 4;
    }
    labDefenses = labProgress = labOrderNodes = 0;

    // Non-main threads go directly to iterative_deepening()
    if (!is_mainthread())
    {
        iterative_deepening();
        return;
    }

    main_manager()->tm.init(limits, rootPos.side_to_move(), rootPos.game_ply(), options,
                            main_manager()->originalTimeAdjust);
    tt.new_search();
    main_manager()->updates.onStart();

    if (rootMoves.empty())
    {
        main_manager()->updates.onUpdateNoMoves({0, {-VALUE_MATE, rootPos}});
        main_manager()->updates.onBestmove(UCIEngine::move(Move::none()), "");
        return;
    }

    // Main thread starts non-main threads, and begins own search
    threads.start_searching();
    bool uciPvSent = iterative_deepening();

    // No intervention during the two adversarial searches. The reply model
    // can veto sampling, never promote an action or replace either score.
    const bool consent = int(options["LabConsent"]) && canForecast && Lab::enabled(options)
                      && !int(options["LabConditional"]) && !int(options["LabRelay"])
                      && !int(options["LabCanopy"]) && !int(options["LabRunway"])
                      && !int(options["LabDeadline"]) && !int(options["LabHorizon"])
                      && int(options["LabNearEqualCp"]) == 6 && int(options["LabMaxTopCp"]) == 40;
    const u64 primary = consent ? u64(nodes) : 0;
    bool veto = false;
    if (consent && !threads.stop && uciPvSent && rootDepth == 17 && rootMoves[0].pv.size() >= 2
        && Lab::near_equal(rootPos, rootMoves, options, true))
    {
        solve_relay(true);
        const auto& a = labRelay.paths[0];
        const auto& b = labRelay.paths[1];
        if (labRelay.ready && std::max({std::abs(a.replyCp), std::abs(b.replyCp),
                                        std::abs(a.localCp), std::abs(b.localCp)}) <= 240)
        {
            const int x = a.replyCp - b.replyCp;
            const int y = b.localCp - a.localCp;
            veto = x + y < 0 || std::min(x, y) < -6;
        }
        // Same root lines; publish measured total work including child edges.
        main_manager()->output_pv(*this, threads, tt, rootDepth);
    }

    // When we reach the maximum depth, we can arrive here without a raise of
    // threads.stop. However, if we are pondering or in an infinite search,
    // the UCI protocol states that we shouldn't print the best move before the
    // GUI sends a "stop" or "ponderhit" command. We therefore simply wait here
    // until the GUI sends one of those commands.
    while (!threads.stop && (main_manager()->ponder || limits.infinite))
    {}

    // Stop the threads if not already stopped (also raise the stop if "ponderhit"
    // just reset threads.ponder).
    threads.stop = true;

    // Wait until all threads have finished
    threads.wait_for_search_finished();

    // When playing in 'nodes as time' mode, subtract the searched nodes from
    // the available ones before exiting.
    if (limits.npmsec)
        main_manager()->tm.advance_nodes_time(threads.nodes_searched()
                                              - limits.inc[rootPos.side_to_move()]);

    Worker* bestThread = this;

    if (!limits.depth)
        bestThread = threads.get_best_thread()->worker.get();

    main_manager()->bestPreviousScore        = bestThread->rootMoves[0].score;
    main_manager()->bestPreviousAverageScore = bestThread->rootMoves[0].averageScore;

    if (bestThread->rootMoves[0].pv.size() == 1
        && bestThread->rootMoves[0].extract_ponder_from_tt(tt, rootPos))
        uciPvSent = false;

    // Send PV info if it has changed since last output in iterative_deepening()
    if (!uciPvSent || bestThread != this)
        main_manager()->output_pv(*bestThread, threads, tt, bestThread->rootDepth);

    // Never replace the reported MultiPV scores with policy scores. Require a
    // completed iteration on the worker which produced the final PV.
    const int pick = Lab::choose(bestThread->rootPos, bestThread->rootMoves, options,
                                 uciPvSent && bestThread == this, veto);
    const auto& chosen = bestThread->rootMoves[pick].pv;
    std::string ponder;
    if (chosen.size() > 1)
        ponder = UCIEngine::move(chosen[1]);

    sync_cout << "info string lab-natural-clock enabled=" << int(rootPos.uses_lab_natural_clock())
              << " count=" << rootPos.lab_natural_count(rootPos.side_to_move())
              << " other=" << rootPos.lab_natural_count(~rootPos.side_to_move()) << sync_endl;
    sync_cout << "info string lab-tension enabled=" << int(rootPos.uses_lab_tension()) << sync_endl;
    sync_cout << "info string lab-plan pressure=" << int(options["LabPressure"])
              << " focus=" << bestThread->labFocus << " defenses=" << bestThread->labDefenses
              << " order_nodes=" << bestThread->labOrderNodes << " progress=" << bestThread->labProgress
              << sync_endl;
    if (int(options["LabHorizon"]))
    {
        const auto& h = bestThread->labHorizon;
        const auto& c = bestThread->labConditional;
        std::string detail;
        int idx = 0;
        auto append = [&](const auto& b) {
            const auto key = std::to_string(idx++) + "=";
            detail += " m" + key + std::to_string(b.move.raw())
                    + " r" + key + std::to_string(b.reply.raw())
                    + " n" + key + std::to_string(b.nodes);
        };
        for (const auto& b : c.branches)
        {
            append(b);
            for (const auto& t : b.tails)
                append(t);
        }
        sync_cout << "info string lab-horizon active=" << int(h.active) << " targets=" << c.targets
                  << " tested=" << c.tested << " nodes=" << c.nodes << " visits=" << c.visits
                  << " used=" << c.used << " fallback=" << c.fallback << " full=" << c.full
                  << " next=" << h.tested << " entered=" << h.visits << " returned=" << h.used
                  << " resumed=" << h.fallback << " pv=" << h.full << detail << sync_endl;
    }
    if (int(options["LabConsent"]))
    {
        const auto& r = labRelay;
        std::string detail;
        for (usize i = 0; i < 2; ++i)
        {
            const auto& b = r.paths[i];
            const auto ix = std::to_string(i) + "=";
            detail += " m" + ix + std::to_string(consent ? b.move.raw() : 0)
                    + " r" + ix + std::to_string(consent ? b.reply.raw() : 0)
                    + " n" + ix + std::to_string(consent ? b.forecast : 0)
                    + " q" + ix + std::to_string(consent && b.reply ? 65536 + b.replyCp : 0)
                    + " f" + ix + std::to_string(consent && !b.tail.empty() ? b.tail[0].raw() : 0)
                    + " w" + ix + std::to_string(consent ? b.valuation : 0)
                    + " c" + ix + std::to_string(consent && !b.tail.empty() ? 65536 + b.localCp : 0);
        }
        sync_cout << "info string lab-consent active=" << int(consent) << " primary=" << primary
                  << " tested=" << (consent ? r.tested : 0) << " solved=" << (consent ? r.solved : 0)
                  << " nodes=" << (consent ? r.nodes : 0) << " blocked=" << int(veto)
                  << detail << sync_endl;
    }
    if (int(options["LabRelay"]))
    {
        const auto& r = bestThread->labRelay;
        std::string detail;
        for (usize i = 0; i < r.paths.size(); ++i)
        {
            const auto& b = r.paths[i];
            const auto ix = std::to_string(i) + "=";
            detail += " m" + ix + std::to_string(b.move.raw())
                    + " r" + ix + std::to_string(b.reply.raw())
                    + " n" + ix + std::to_string(b.forecast)
                    + " f" + ix + std::to_string(b.tail.empty() ? 0 : b.tail[0].raw())
                    + " w" + ix + std::to_string(b.valuation)
                    + " v" + ix + std::to_string(b.tail.empty() ? 0 : 32001 + b.value)
                    + " q" + ix + std::to_string(b.tail.empty() ? 0 : 65536 + b.localCp)
                    + " p" + ix + std::to_string(b.tail.empty() ? 0 : 65536 + b.rootCp);
        }
        sync_cout << "info string lab-relay active=" << int(r.active) << " tested=" << r.tested
                  << " solved=" << r.solved << " ready=" << int(r.ready) << " nodes=" << r.nodes
                  << " hits=" << r.hits << " first=" << r.first << " second=" << r.second
                  << detail << sync_endl;
    }
    if (int(options["LabCanopy"]))
    {
        const auto& c = bestThread->labCanopy;
        std::string detail;
        for (usize i = 0; i < c.lanes.size(); ++i)
            detail += " lane" + std::to_string(i) + "=" + std::to_string(c.lanes[i]);
        sync_cout << "info string lab-canopy active=" << int(c.active) << " tested=" << c.tested
                  << " raised=" << c.raised << " nodes=" << c.nodes << " roots=" << c.roots
                  << " prior=" << c.prior << " odd=" << c.odd << " layers=" << c.layers
                  << detail << sync_endl;
    }
    if (std::string(options["LabFates"]) != "off")
        sync_cout << "info string lab-fates" << bestThread->labFates.trace() << sync_endl;
    if (int(options["LabLattice"]))
    {
        const auto& l = bestThread->labLattice;
        std::string detail;
        for (usize i = 0; i < l.levels.size(); ++i)
            detail += " ply" + std::to_string(i) + "=" + std::to_string(l.levels[i]);
        for (usize i = 0; i < l.charges.size(); ++i)
            detail += " fee" + std::to_string(i) + "=" + std::to_string(l.charges[i]);
        sync_cout << "info string lab-lattice active=" << int(l.active)
                  << " tested=" << l.tested << " starts=" << l.starts << " second=" << l.second
                  << " pv=" << l.pv << " cut=" << l.cut << " all=" << l.all << " odd=" << l.odd
                  << " inherited=" << l.inherited << " spent=" << l.spent << " ranks=" << l.ranks
                  << " depths=" << l.depths << " scouts=" << l.scouts << " raised=" << l.raised
                  << detail << sync_endl;
    }
    if (int(options["LabLagged"]))
    {
        const auto& l = bestThread->labLagged;
        sync_cout << "info string lab-lagged active=" << int(bool(l.bank))
                  << " lower=" << l.lower << " upper=" << l.upper << " exact=" << l.exact
                  << " published=" << l.published << " tested=" << l.tested
                  << " positive=" << l.positive << " rise=" << l.rise << " fall=" << l.fall
                  << " qhits=" << l.qhits << " odd=" << l.odd << " before=" << l.before
                  << " after=" << l.after << " depth=" << l.firstDepth << " n=" << l.firstN
                  << " up=" << l.firstUp << " sum=" << l.firstSum << " start=" << l.firstFrom
                  << " end=" << l.firstTo << sync_endl;
    }
    if (int(options["LabEncore"]))
    {
        const auto& e = bestThread->labEncore;
        std::string detail;
        for (usize i = 0; i < e.lanes.size(); ++i)
            detail += " lane" + std::to_string(i) + "=" + std::to_string(e.lanes[i]);
        sync_cout << "info string lab-encore active=" << int(e.active) << " inside=" << int(e.inside)
                  << " tested=" << e.tested << " raised=" << e.raised << " odd=" << e.odd
                  << " captures=" << e.captures << " nodes=" << e.nodes << " before=" << e.before
                  << " after=" << e.after << " restored=" << e.restored << " replaced=" << e.replaced
                  << detail << sync_endl;
    }
    if (int(options["LabScarce"]))
    {
        const auto& r = bestThread->labScarce;
        sync_cout << "info string lab-scarce active=" << int(r.active) << " marked=" << int(r.marked)
                  << " tested=" << r.tested << " pv=" << r.pv << " front=" << r.front
                  << " plies=" << r.plies << " depths=" << r.depths << " nodes=" << r.nodes
                  << " seen=" << r.seen << " changed=" << r.changed << " units=" << r.units
                  << " behind=" << r.behind << " other=" << r.other
                  << " before0=" << r.first[0].before << " after0=" << r.first[0].after
                  << " before1=" << r.first[1].before << " after1=" << r.first[1].after << sync_endl;
    }
    if (int(options["LabSettlement"]))
    {
        const auto& r = bestThread->labSettlement;
        sync_cout << "info string lab-settlement active=" << int(r.active) << " tested=" << r.tested
                  << " quiet=" << r.quiet << " escape=" << r.escape << " checking=" << r.checking
                  << " other=" << r.other << " pv=" << r.pv << " raised=" << r.raised
                  << " cut=" << r.cut << " outer=" << r.outer << " nodes=" << r.nodes
                  << " nesting=" << r.nesting << sync_endl;
    }
    if (int(options["LabCapital"]))
    {
        const auto& r = bestThread->labCapital;
        std::string detail;
        for (usize i = 0; i < r.first.size(); ++i)
        {
            const auto& s = r.first[i];
            const auto suffix = std::to_string(i) + "=";
            detail += " ply" + suffix + std::to_string(s.ply)
                    + " red" + suffix + std::to_string(s.red)
                    + " black" + suffix + std::to_string(s.black)
                    + " turn" + suffix + std::to_string(s.turn)
                    + " p" + suffix + std::to_string(s.p)
                    + " w" + suffix + std::to_string(s.w)
                    + " b" + suffix + std::to_string(s.b)
                    + " initial" + suffix + std::to_string(s.initial)
                    + " before" + suffix + std::to_string(s.before)
                    + " after" + suffix + std::to_string(s.after);
        }
        sync_cout << "info string lab-capital active=" << int(r.active) << " pawns=" << r.pawns
                  << " rooks=" << r.rooks << " majors=" << r.majors << " seen=" << r.seen
                  << " tested=" << r.tested << " kept=" << r.kept << " empty=" << r.empty
                  << " late=" << r.late << " gain=" << r.gain << " cost=" << r.cost
                  << detail << sync_endl;
    }
    if (int(options["LabRunway"]))
    {
        const auto& r = bestThread->labRunway;
        std::string detail;
        for (int i = 0; i < 2; ++i)
        {
            const auto& s = r.first[i];
            const std::string suffix = std::to_string(i) + "=";
            detail += " ply" + suffix + std::to_string(s.ply)
                    + " red" + suffix + std::to_string(s.red)
                    + " black" + suffix + std::to_string(s.black)
                    + " turn" + suffix + std::to_string(s.turn)
                    + " ours" + suffix + std::to_string(s.ours)
                    + " theirs" + suffix + std::to_string(s.theirs)
                    + " before" + suffix + std::to_string(s.before)
                    + " after" + suffix + std::to_string(s.after);
        }
        sync_cout << "info string lab-runway active=" << int(r.active)
                  << " home=" << r.home << " away=" << r.away << " seen=" << r.seen
                  << " tested=" << r.tested << " gain=" << r.gain << " charge=" << r.charge
                  << " late=" << r.late << detail << sync_endl;
    }
    if (int(options["LabDeadline"]))
    {
        const auto& d = bestThread->labDeadline;
        sync_cout << "info string lab-deadline active=" << int(d.active) << " seen=" << d.seen
                  << " tested=" << d.tested << " units=" << d.units << " capped=" << d.capped
                  << " opposite=" << d.opposite << " ply=" << d.ply << " red=" << d.red
                  << " black=" << d.black << " turn=" << d.turn << " before=" << d.before
                  << " after=" << d.after << sync_endl;
    }
    if (int(options["LabConditional"]))
    {
        const auto& c = bestThread->labConditional;
        std::string detail;
        for (usize i = 0; i < c.branches.size(); ++i)
        {
            const auto& b = c.branches[i];
            const auto key = std::to_string(i) + "=";
            detail += " m" + key + std::to_string(b.move.raw())
                    + " r" + key + std::to_string(b.reply.raw())
                    + " n" + key + std::to_string(b.nodes);
        }
        sync_cout << "info string lab-conditional active=" << int(c.active)
                  << " targets=" << c.targets << " tested=" << c.tested << " nodes=" << c.nodes
                  << " visits=" << c.visits << " used=" << c.used << " fallback=" << c.fallback
                  << " full=" << c.full << detail << sync_endl;
    }
    if (int(options["LabWitness"]))
    {
        const auto& w = bestThread->labWitness;
        sync_cout << "info string lab-witness active=" << int(w.active) << " tested=" << w.tested
                  << " odd=" << w.odd << " first=" << w.first << " second=" << w.second
                  << " failed=" << w.failed << " empty=" << w.empty << " moves=" << w.moves
                  << " layers=" << w.layers << " nodes=" << w.nodes << " clipped=" << w.clipped
                  << sync_endl;
    }
    if (bestThread->labRegret.enabled)
    {
        const auto& h = bestThread->labRegret;
        sync_cout << "info string lab-regret active=" << int(h.active) << " seen=" << h.seen
                  << " tested=" << h.tested << " units=" << h.units << " v=" << h.firstValue
                  << " dot=" << h.firstDot << " cost=" << h.firstCost << " x=" << h.sample << sync_endl;
    }
    if (int(options["LabFrontier"]))
    {
        const auto& f = bestThread->labFrontier;
        sync_cout << "info string lab-frontier active=" << int(f.active) << " tested=" << f.tested
                  << " units=" << f.units << " odd=" << f.odd << " raised=" << f.raised
                  << " before=" << f.before << " after=" << f.after << sync_endl;
    }
    if (int(options["LabReply"]))
    {
        const auto& r = bestThread->labReply;
        sync_cout << "info string lab-reply active=" << int(r.active) << " saved=" << r.saved
                  << " tested=" << r.tested << " alternate=" << r.alternate
                  << " raised=" << r.raised << " nodes=" << r.nodes << sync_endl;
    }
    if (bestThread->labReturn.active)
    {
        const auto& head = bestThread->labReturn;
        sync_cout << "info string lab-return x=" << head.describe() << " anchor=" << head.origin
                  << " hits=" << head.hits << " units=" << head.units << sync_endl;
    }
    if (bestThread->labFocus & 24)
        sync_cout << "info string lab-opportunity ring=" << bestThread->labRing
                  << " escort=" << bestThread->labEscort << sync_endl;
    if (bestThread->labFocus & 32)
        sync_cout << "info string lab-rival eligible=" << bestThread->labRival.eligible
                  << " tested=" << bestThread->labRival.tested << sync_endl;
    if (bestThread->labFocus & 128)
        sync_cout << "info string lab-threat eligible=" << bestThread->labThreat.eligible
                  << " restored=" << bestThread->labThreat.restored
                  << " forks=" << bestThread->labThreat.forks << sync_endl;
    if (int(options["LabOpenContact"]))
        sync_cout << "info string lab-open-contact eligible=" << bestThread->labOpenContact.eligible
                  << " restored=" << bestThread->labOpenContact.restored << sync_endl;
    if (bestThread->labFocus & 256)
        sync_cout << "info string lab-reserve ply=" << bestThread->labReserve.ply
                  << " majors=" << bestThread->labReserve.majors
                  << " active=" << int(bestThread->labReserve.pieces != 0)
                  << " hits=" << bestThread->labReserve.hits
                  << " units=" << bestThread->labReserve.units << sync_endl;
    if (bestThread->labFocus & 512)
        sync_cout << "info string lab-trade red=" << bestThread->labTrade.material[WHITE]
                  << " black=" << bestThread->labTrade.material[BLACK]
                  << " active=" << int(bestThread->labTrade.active)
                  << " hits=" << bestThread->labTrade.hits
                  << " saturated=" << bestThread->labTrade.saturated
                  << " units=" << bestThread->labTrade.units << sync_endl;
    if (bestThread->labFocus & 1024)
        sync_cout << "info string lab-breach red=" << bestThread->labBreach.guards[WHITE]
                  << " black=" << bestThread->labBreach.guards[BLACK]
                  << " majors=" << bestThread->labBreach.majors
                  << " attackers=" << bestThread->labBreach.attackers
                  << " active=" << int(bestThread->labBreach.active)
                  << " hits=" << bestThread->labBreach.hits
                  << " units=" << bestThread->labBreach.units << sync_endl;
    sync_cout << "info string lab-practical mode=" << int(options["LabPractical"])
              << " restored=" << bestThread->labRestored << sync_endl;
    sync_cout << "info string lab-quiet-checks enabled=" << int(bestThread->labQuietChecks.enabled)
              << " searched=" << bestThread->labQuietChecks.searched
              << " cutoffs=" << bestThread->labQuietChecks.cutoffs << sync_endl;
    auto bestmove = UCIEngine::move(chosen[0]);
    main_manager()->updates.onBestmove(bestmove, ponder);
}

// Main iterative deepening loop. It calls search() repeatedly with increasing
// depth until the allocated thinking time has been consumed, the user stops
// the search, or the maximum search depth is reached.
bool Search::Worker::iterative_deepening(bool neutral, Depth neutralDepth) {

    SearchManager* mainThread = (is_mainthread() && !neutral ? main_manager() : nullptr);

    PVMoves pv;

    RootPVMoves lastBestMovePV;
    Depth       lastBestMoveDepth = 0;
    Value       lastBestMoveScore = -VALUE_INFINITE;

    Value  alpha, beta;
    Value  bestValue     = -VALUE_INFINITE;
    Color  us            = rootPos.side_to_move();
    double timeReduction = 1, totBestMoveChanges = 0;
    int    delta, iterIdx                        = 0;

    // Allocate stack with extra size to allow access from (ss - 7) to (ss + 2):
    // (ss - 7) is needed for update_continuation_histories(ss - 1) which accesses (ss - 6),
    // (ss + 2) is needed for initialization of cutOffCnt.
    Stack  stack[MAX_PLY + 10] = {};
    Stack* ss                  = stack + 7;

    for (int i = 7; i > 0; --i)
    {
        (ss - i)->continuationHistory =
          &continuationHistory[0][0][NO_PIECE][0];  // Use as a sentinel
        (ss - i)->continuationCorrectionHistory = &continuationCorrectionHistory[NO_PIECE][0];
        (ss - i)->staticEval                    = VALUE_NONE;
    }

    for (int i = 0; i <= MAX_PLY + 2; ++i)
        (ss + i)->ply = i;

    ss->pv = &pv;

    if (mainThread)
    {
        if (mainThread->bestPreviousScore == VALUE_INFINITE)
            mainThread->iterValue.fill(VALUE_ZERO);
        else
            mainThread->iterValue.fill(mainThread->bestPreviousScore);
    }

    usize multiPV = neutral ? 1 : usize(options["MultiPV"]);
    const bool rivalPair = (labFocus & 32) && multiPV == 2 && !rootPos.checkers()
                        && Lab::major_count(rootPos) > 4;
    labThreat.active = (labFocus & 128) && multiPV == 2 && rootMoves.size() >= 2
                    && !rootPos.checkers() && Lab::major_count(rootPos) > 4;
    labOpenContact.active = int(options["LabOpenContact"]) && !labFocus && !labEndgame
                         && int(options["MultiPV"]) == 2 && multiPV == 2 && rootMoves.size() >= 2
                         && !rootPos.checkers() && Lab::major_count(rootPos) > 4;
    if (!neutral && Lab::enabled(options))
        multiPV = std::max(multiPV, usize(2));
    const int pressure = neutral ? 0 : int(options["LabPressure"]);
    const bool fullRootDepth = !neutral && int(options["LabFullRootDepth"]) != 0;
    labInitiative = !neutral && Lab::major_count(rootPos) > 2 ? int(options["LabInitiative"]) : 0;
    labRootLmr = {};
    labRootRecheck = {};
    labRootRecheck.enabled = fullRootDepth && int(options["LabRootRecheck"]) != 0;

    multiPV = std::min(multiPV, rootMoves.size());

    int  searchAgainCounter = 0;
    int  failHighRecovery   = 0;
    bool uciPvSent          = false;

    lowPlyHistory.fill(99);

    for (Color c : {WHITE, BLACK})
        for (int i = 0; i < UINT_16_HISTORY_SIZE; i++)
            mainHistory[c][i] = mainHistory[c][i] * 747 / 1024;

    // Iterative deepening loop until requested to stop or the target depth is reached
    while (rootDepth + 1 < MAX_PLY && !threads.stop
           && !(limits.depth && mainThread && rootDepth >= limits.depth)
           && !(neutral && rootDepth >= neutralDepth))
    {
        rootDepth++;
        if (labLagged.bank && rootDepth >= 9 && rootDepth <= 17)
            labLagged.publish();
        if (!neutral && labRelay.active && rootDepth == 17 && !rootMoves[0].is_inexact()
            && !is_decisive(rootMoves[0].score)
            && std::abs(UCIEngine::to_cp(rootMoves[0].score, rootPos)) <= 120)
        {
            solve_relay();
            if (threads.stop)
                break;
        }
        if (!neutral && ((labConditional.active && rootDepth == 15 && Lab::major_count(rootPos) >= 3)
                         || (labHorizon.active && rootDepth == 17))
            && !rootMoves[0].is_inexact() && !is_decisive(rootMoves[0].score)
            && UCIEngine::to_cp(rootMoves[0].score, rootPos) <= 150)
        {
            predict_replies();
            if (threads.stop)
                break;
        }
        const bool finalIteration = limits.depth && rootDepth == limits.depth;
        const bool keepRootDepth  = finalIteration && fullRootDepth;
        Depth      minRootDepth   = rootDepth;
        usize      rootAttempts   = 0;

        // Age out PV variability metric and signal the start of a new iteration
        if (mainThread)
        {
            totBestMoveChanges /= 2;
            uciPvSent = false;
        }

        // Save the last iteration's scores before the first PV line is searched and
        // all the move scores except the (new) PV are set to -VALUE_INFINITE.
        for (usize i = 0; i < rootMoves.size(); ++i)
        {
            rootMoves[i].previousScore      = rootMoves[i].score;
            rootMoves[i].previousPV         = rootMoves[i].pv;
            rootMoves[i].previousScoreExact = i < multiPV;
        }

        usize pvFirst = 0;
        pvLast        = rootMoves.size();

        // Keep the actual moves, not indices: aspiration retries sort rootMoves.
        // Reuse only a completed, close pair, never a bound, mate or extra PV.
        labRival.leader = labRival.challenger = Move::none();
        labRival.seen = false;
        if (rivalPair && multiPV == 2 && rootDepth >= 8
            && !rootMoves[0].is_inexact() && !rootMoves[1].is_inexact()
            && rootMoves[0].previousPV[0] != rootMoves[1].previousPV[0]
            && std::abs(rootMoves[0].previousScore) <= 240
            && rootMoves[0].previousScore >= rootMoves[1].previousScore
            && rootMoves[0].previousScore - rootMoves[1].previousScore <= LAB_ROOT_LMR_MARGIN)
        {
            labRival.leader     = rootMoves[0].previousPV[0];
            labRival.challenger = rootMoves[1].previousPV[0];
            ++labRival.eligible;
        }

        // Once, BEFORE the final iteration: when only the previous leader
        // expects an immediate capture, search its close maneuvering rival
        // first. Move the whole record with its PV, score and history. The
        // ordinary two searches and their final score ordering are untouched.
        if (finalIteration && (labFocus & 2048))
        {
            const int majors = Lab::major_count(rootPos);
            int first = -1, second = -1;
            if (keepRootDepth && rootDepth >= 8 && int(options["MultiPV"]) == 2 && multiPV == 2
                && majors >= 9 && !rootMoves[0].is_inexact() && !rootMoves[1].is_inexact()
                && !is_decisive(rootMoves[0].previousScore) && !is_decisive(rootMoves[1].previousScore)
                && rootMoves[0].previousPV.size() >= 2 && rootMoves[1].previousPV.size() >= 2)
            {
                const int top = UCIEngine::to_cp(rootMoves[0].previousScore, rootPos);
                const int gap = top - UCIEngine::to_cp(rootMoves[1].previousScore, rootPos);
                if (-15 <= top && top < 40 && 0 <= gap && gap <= 6)
                {
                    first  = early_capture(rootPos, rootMoves[0].previousPV);
                    second = early_capture(rootPos, rootMoves[1].previousPV);
                }
            }
            const bool switched = first == 1 && second == 0;
            if (switched)
                std::swap(rootMoves[0], rootMoves[1]);
            if (mainThread)
                sync_cout << "info string lab-maneuver majors=" << majors << " first=" << first
                          << " second=" << second << " switched=" << int(switched) << sync_endl;
        }

        if (!threads.increaseDepth)
            searchAgainCounter++;

        // MultiPV loop: we perform a full root search for each PV line
        for (pvIdx = 0; pvIdx < multiPV; ++pvIdx)
        {
            labWitness.used = 0;  // One allowance including all aspiration retries.
            labCanopy.used = 0;
            if (keepRootDepth && labRootRecheck.enabled && pvIdx < labRootRecheck.counts.size())
                labRootRecheck.tried = {};
            lastIterationIdxPV = rootMoves[pvIdx].previousPV;

            // Reset UCI info selDepth for each depth and each PV line
            selDepth = 0;

            // Reset aspiration window starting size
            delta     = 10 + threadIdx % 8 + std::abs(rootMoves[pvIdx].meanSquaredScore) / 39201;
            Value avg = rootMoves[pvIdx].averageScore;
            alpha     = std::max(avg - delta, -VALUE_INFINITE);
            beta      = std::min(avg + delta, VALUE_INFINITE);

            // Adjust optimism based on root move's averageScore
            optimism[us]  = 92 * avg / (std::abs(avg) + 96);
            // Favour practical play at near-equal roots. Fade towards the
            // original evaluation for decisive lines and late quiet endings.
            const int balance = std::max(0, 160 - std::abs(avg));
            const int activity = std::clamp(120 - rootPos.rule60_count(), 0, 120);
            optimism[us] += pressure * balance * activity / (160 * 120);
            optimism[~us] = -optimism[us];

            // Start with a small aspiration window and, in the case of a fail
            // high/low, enlarge the window progressively.
            int failedHighCnt = 0;
            if (!pvIdx)
                failHighRecovery = std::max(0, failHighRecovery - 2);
            while (true)
            {
                // Adjust the effective depth searched, but ensure at least one
                // effective increment for every four searchAgain steps (see issue #2717).
                // Fixed-depth experiment: keep the final root call at the requested
                // depth on every aspiration retry, for every PV. Internal reductions
                // and all preceding iterations retain their normal behavior.
                const Depth adjustedDepth = keepRootDepth
                                            ? rootDepth
                                            : std::max(1, rootDepth - failedHighCnt - failHighRecovery
                                                            - 3 * (searchAgainCounter + 1) / 4);
                if (mainThread && finalIteration)
                {
                    minRootDepth = std::min(minRootDepth, adjustedDepth);
                    ++rootAttempts;
                }
                bestValue           = search<Root>(rootPos, ss, alpha, beta, adjustedDepth, false);

                // Bring the best move to the front. It is critical that sorting
                // is done with a stable algorithm because all the values but the
                // first and eventually the new best one is set to -VALUE_INFINITE
                // and we want to keep the same order for all the moves except the
                // new PV that goes to the front. Note that in the case of MultiPV
                // search the already searched PV lines are preserved.
                std::stable_sort(rootMoves.begin() + pvIdx, rootMoves.begin() + pvLast);

                // If search has been stopped, we break immediately. Sorting is
                // safe because RootMoves is still valid, although it refers to
                // the previous iteration.
                if (threads.stop)
                    break;

                // When failing high/low give some update before a re-search. To avoid
                // excessive output that could hang GUIs like Fritz 19, only start
                // at nodes > 10M (rather than depth N, which can be reached quickly).
                if (mainThread && multiPV == 1 && (bestValue <= alpha || bestValue >= beta)
                    && nodes > NODES_LIMIT_OUTPUT)
                    main_manager()->output_pv(*this, threads, tt, rootDepth);

                // In case of failing low/high increase aspiration window and re-search,
                // otherwise exit the loop.
                if (bestValue <= alpha)
                {
                    beta  = alpha;
                    alpha = std::max(bestValue - delta, -VALUE_INFINITE);

                    failedHighCnt = 0;
                    if (mainThread)
                        mainThread->stopOnPonderhit = false;
                }
                else if (bestValue >= beta)
                {
                    alpha = std::max(beta - delta, alpha);
                    beta  = std::min(bestValue + delta, VALUE_INFINITE);
                    ++failedHighCnt;
                }
                else
                    break;

                delta += 44 * delta / 128;

                assert(alpha >= -VALUE_INFINITE && beta <= VALUE_INFINITE);
            }

            // Gradually increase depth after reduced depth search
            if (failedHighCnt > 0 && !pvIdx)
                failHighRecovery = (failedHighCnt + 1) / 2 + 2;

            if (threads.stop && pvIdx)
            {
                // In multiPV analysis we do not let aborted searches spoil
                // mated-in/TB loss scores from a completed search in an earlier
                // PV line. Hence we guard against an aborted pvIdx line overtaking
                // pvIdx - 1 when pvIdx - 1 is a proven loss. Moreover, we do not
                // trust an exact loss score from an aborted search.
                if ((is_loss(rootMoves[pvIdx - 1].score) && rootMoves[pvIdx] < rootMoves[pvIdx - 1])
                    || rootMoves[pvIdx].is_exact_loss())
                {
                    // If previousScore is exact and worse than pvIdx - 1, we
                    // can safely use it. If it is equal, we make sure it cannot
                    // overtake pvIdx - 1.
                    if (rootMoves[pvIdx].previousScore != -VALUE_INFINITE
                        && rootMoves[pvIdx].previousScoreExact
                        && rootMoves[pvIdx].previousScore <= rootMoves[pvIdx - 1].score)
                    {
                        rootMoves[pvIdx].score = rootMoves[pvIdx].uciScore =
                          rootMoves[pvIdx].previousScore;
                        rootMoves[pvIdx].previousScore = -VALUE_INFINITE;
                        rootMoves[pvIdx].pv            = rootMoves[pvIdx].previousPV;
                        rootMoves[pvIdx].unset_inexact();
                    }

                    // Otherwise, if we can, we cap the score to the best possible, and mark
                    // the score as inexact (also a valid excuse for the incomplete PV).
                    else
                    {
                        if (is_loss(rootMoves[pvIdx - 1].score))
                        {
                            rootMoves[pvIdx].score = rootMoves[pvIdx].uciScore =
                              rootMoves[pvIdx - 1].score;
                            rootMoves[pvIdx].previousScore = -VALUE_INFINITE;
                            rootMoves[pvIdx].pv.resize(1);
                            rootMoves[pvIdx].inexactUpper = true;
                        }
                        else
                            rootMoves[pvIdx].inexactUpper = false;

                        rootMoves[pvIdx].inexactLower = !rootMoves[pvIdx].inexactUpper;
                    }
                }

                // Finally, we mark all loss scores from partially searched moves as inexact.
                for (usize i = pvIdx + 1; i < multiPV; ++i)
                    if (rootMoves[i].is_exact_loss())
                        rootMoves[i].inexactLower = true;
            }

            // Sort the PV lines searched so far and update the GUI
            std::stable_sort(rootMoves.begin() + pvFirst, rootMoves.begin() + pvIdx + 1);

            if (mainThread && !threads.stop && (pvIdx + 1 == multiPV || nodes > NODES_LIMIT_OUTPUT))
            {
                main_manager()->output_pv(*this, threads, tt, rootDepth);
                uciPvSent = (pvIdx + 1 == multiPV);
            }

            if (threads.stop)
                break;
        }

        // Only use the two finished lines, never transient bounds or a stale PV.
        if (labReply.active && !threads.stop && pvIdx == 2 && rootDepth >= 13 && rootDepth <= 16)
            for (usize i = 0; i < 2; ++i)
            {
                const RootMove& rm = rootMoves[i];
                if (!rm.is_inexact() && is_valid(rm.score) && !is_decisive(rm.score)
                    && rm.pv.size() >= 2 && std::abs(UCIEngine::to_cp(rm.score, rootPos)) <= 40)
                {
                    labReply.prior[2 * (rootDepth - 13) + i] = {rm.pv[0], rm.pv[1]};
                    ++labReply.saved;
                }
            }

        // This measures the depth passed to the root, not seldepth or the
        // depth of every subtree. Report it only after completing all PVs.
        if (mainThread && finalIteration && !threads.stop && pvIdx == multiPV)
        {
            sync_cout << "info string lab-root-depth target=" << rootDepth << " min=" << minRootDepth
                      << " lines=" << multiPV << " attempts=" << rootAttempts
                      << " full=" << int(keepRootDepth) << sync_endl;
            sync_cout << "info string lab-root-lmr reduced=" << labRootLmr.reduced
                      << " low=" << labRootLmr.low << " near=" << labRootLmr.near
                      << " maxcut=" << labRootLmr.maxReduction << " nodes=" << labRootLmr.nodes
                      << sync_endl;
            sync_cout << "info string lab-root-recheck enabled=" << int(labRootRecheck.enabled)
                      << " first=" << labRootRecheck.counts[0]
                      << " second=" << labRootRecheck.counts[1]
                      << " raised=" << labRootRecheck.raised << " nodes=" << labRootRecheck.nodes
                      << sync_endl;
        }

        const bool forgottenMate = lastBestMoveScore != -VALUE_INFINITE
                                && is_decisive(lastBestMoveScore)
                                && (std::abs(rootMoves[0].score) < std::abs(lastBestMoveScore)
                                    || rootMoves[0].is_inexact());

        if (!threads.stop)
        {
            if (lastBestMovePV.empty() || lastBestMovePV[0] != rootMoves[0].pv[0])
                lastBestMoveDepth = rootDepth;

            // Do not replace (shorter) mate scores from a previous iteration
            if (!forgottenMate)
            {
                lastBestMovePV    = rootMoves[0].pv;
                lastBestMoveScore = rootMoves[0].score;
            }
        }

        const bool abortedLossSearch = threads.stop && !pvIdx && rootMoves[0].is_exact_loss();

        // An exact mated-in/TB-loss score from an aborted search cannot be
        // trusted: the loss could be delayed or refuted upon exploring the
        // remaining root-moves. Thus here we roll back to the score from the
        // previous iteration. We do the same if a search has failed to recover
        // a mate score that was found in a previous iteration.
        if (abortedLossSearch || (rootMoves[0].score != -VALUE_INFINITE && forgottenMate))
        {
            // Bring the last best move to the front for best thread selection
            if (!lastBestMovePV.empty())
            {
                Utility::move_to_front(rootMoves, [&lastPV = std::as_const(lastBestMovePV)](
                                                    const auto& rm) { return rm == lastPV[0]; });
                rootMoves[0].score = rootMoves[0].uciScore = lastBestMoveScore;
                rootMoves[0].pv                            = lastBestMovePV;
                rootMoves[0].unset_inexact();

                if (mainThread)
                    uciPvSent = false;
            }
            // For an aborted d1 search we label the loss score as inexact
            else if (abortedLossSearch)
                rootMoves[0].inexactLower = true;
        }

        // Have we found a "mate in x" after a completed iteration?
        if (limits.mate && !threads.stop && is_decisive(rootMoves[0].score)
            && VALUE_MATE - std::abs(rootMoves[0].score) <= 2 * limits.mate)
            threads.stop = true;

        if (!mainThread)
            continue;

        // Use part of the gained time from a previous stable move for the current move
        for (auto&& th : threads)
        {
            totBestMoveChanges += th->worker->bestMoveChanges;
            th->worker->bestMoveChanges = 0;
        }

        // Do we have time for the next iteration? Can we stop searching now?
        if (limits.use_time_management() && !threads.stop && !mainThread->stopOnPonderhit)
        {
            u64 nodesEffort = rootMoves[0].effort * 100000 / std::max(u64(1), u64(nodes));

            double fallingEval = (16.93 + 2.73 * (mainThread->bestPreviousAverageScore - bestValue)
                                  + 0.8 * (mainThread->iterValue[iterIdx] - bestValue))
                               / 100.0;
            fallingEval        = std::clamp(fallingEval, 0.610, 1.860);

            // If the bestMove is stable over several iterations, reduce time accordingly
            timeReduction = std::clamp(
              interpolate(double(rootDepth - lastBestMoveDepth), 8.00, 17.00, 0.670, 1.440), 0.670,
              1.440);

            double reduction =
              (2.100 + mainThread->previousTimeReduction) / (2.480 * timeReduction);

            double bestMoveInstability = 0.960 + 1.630 * totBestMoveChanges / threads.size();

            double highBestMoveEffort = std::clamp(
              interpolate(i64(nodesEffort), i64(78000), i64(94000), 0.960, 0.740), 0.740, 0.960);

            double totalTime = mainThread->tm.optimum() * fallingEval * reduction
                             * bestMoveInstability * highBestMoveEffort;

            if (rootMoves.size() == 1)
                threads.stop = true;

            auto elapsedTime = elapsed();

            // Stop the search if we have exceeded totalTime or maximum time,
            // or if we know that there are no better moves in the analysed line(s).
            if (elapsedTime > std::min(totalTime, double(mainThread->tm.maximum()))
                || rootMoves[multiPV - 1].score >= mate_in(3) || rootMoves[0].score == mated_in(2))
            {
                // If we are allowed to ponder do not stop the search now but
                // keep pondering until the GUI sends "ponderhit" or "stop".
                if (mainThread->ponder)
                    mainThread->stopOnPonderhit = true;
                else
                    threads.stop = true;
            }
            else
                threads.increaseDepth = mainThread->ponder || elapsedTime <= totalTime * 0.26;
        }

        mainThread->iterValue[iterIdx] = bestValue;
        iterIdx                        = (iterIdx + 1) & 3;
    }

    if (!mainThread)
        return false;

    mainThread->previousTimeReduction = timeReduction;

    return uciPvSent;
}


// D16 nominates a bounded frontier. On each of those paths solve the
// responder at ply one and then start a fresh valuation at ply two.
// The only shared outputs are coordinates, the raw D15 value and its PV.
// No alpha, history, pressure, optimism or TT entries cross child searches.
void Search::Worker::solve_relay(bool verifyPair) {
    auto& r = labRelay;
    assert(rootDepth == 17 && (r.active != verifyPair) && !r.ready && threads.num_threads() == 1);
    const u64 before = nodes;
    const int initiative = labInitiative;
    const auto recheck = labRootRecheck;
    const auto reductions = labRootLmr;
    const usize rank = pvIdx, end = pvLast;
    RootMoves parent;
    parent.swap(rootMoves);
    const usize count = verifyPair ? 2 : std::min(parent.size(), r.paths.size());
    std::vector<usize> queue;
    for (usize i = 0; i < (verifyPair ? count : parent.size()); ++i)
        queue.push_back(i);
    std::stable_sort(queue.begin() + 2, queue.end(), [&](usize a, usize b) {
        return parent[a].effort > parent[b].effort;
    });

    auto reset = [&] {
        tt.clear_serial();
        tt.new_search();
        clear();
        accumulatorStack.reset();
        nmpMinPly = 0;
        bestMoveChanges = 0;
    };
    auto solve = [&](int ply, u64& work) {
        Value result = VALUE_NONE;
        if (rootPos.rule_judge(result, ply) || result != VALUE_NONE || threads.stop)
            return false;
        rootMoves.clear();
        for (Move m : MoveList<LEGAL>(rootPos))
            rootMoves.emplace_back(m);
        if (rootMoves.empty())
            return false;
        const Depth depth = ply == 1 ? 14 : 15;
        rootPos.use_lab_natural_clock(false);
        rootPos.use_lab_tension(false);
        reset();
        rootDepth = 0;
        nodes = 0;
        iterative_deepening(true, depth);
        work = nodes;
        r.nodes += work;
        rootPos.use_lab_natural_clock(true);
        rootPos.use_lab_tension(true);
        const auto& line = rootMoves.front();
        return !threads.stop && rootDepth == depth && !line.is_inexact() && !line.pv.empty()
            && is_valid(line.score) && !is_decisive(line.score);
    };

    r.inside = true;
    for (usize i = 0; i < count && !threads.stop; ++i)
    {
        auto& b = r.paths[i];
        ++r.tested;
        b.move = parent[queue[i]].pv[0];
        StateInfo one, two;
        rootPos.do_move(b.move, one);
        ++r.nodes;
        if (solve(1, b.forecast))
        {
            b.reply = rootMoves.front().pv[0];
            b.replyCp = UCIEngine::to_cp(rootMoves.front().uciScore, rootPos);
            rootPos.do_move(b.reply, two);
            ++r.nodes;
            if (solve(2, b.valuation))
            {
                const auto& line = rootMoves.front();
                b.tail = line.pv;
                b.value = line.score;
                b.localCp = UCIEngine::to_cp(verifyPair ? line.uciScore : b.value, rootPos);
                b.selective = line.selDepth;
                ++r.solved;
            }
            rootPos.undo_move(b.reply);
        }
        rootPos.undo_move(b.move);
        if (b.tail.empty())
            break;  // Never mix a neutral tail with an adversarial fallback.
        b.rootCp = UCIEngine::to_cp(b.value, rootPos);
    }

    r.inside = false;
    rootPos.use_lab_natural_clock(true);
    rootPos.use_lab_tension(true);
    r.ready = !threads.stop && r.solved == count;
    rootMoves.clear();
    if (r.ready && !verifyPair)
        for (usize i = 0; i < count; ++i)
            rootMoves.push_back(std::move(parent[queue[i]]));
    else
        rootMoves.swap(parent);
    reset();
    lowPlyHistory.fill(99);
    for (Color color : {WHITE, BLACK})
        for (int i = 0; i < UINT_16_HISTORY_SIZE; ++i)
            mainHistory[color][i] = mainHistory[color][i] * 747 / 1024;
    rootDepth = 17;
    labInitiative = initiative;
    labRootRecheck = recheck;
    labRootLmr = {};
    if (verifyPair)
    {
        pvIdx = rank;
        pvLast = end;
        labRootLmr = reductions;
    }
    nodes = before + r.nodes;
}


// Internal iterative deepening one ply down. The single 16 MiB TT is
// overwritten, not copied. No side search survives as a bound, score or
// heuristic: only predicted moves can affect the main tree. At D17, a
// second forecast is possible exactly three plies down (3 + 14 = 17).
void Search::Worker::predict_replies() {
    auto& c = labConditional;
    const Depth iteration = rootDepth;
    assert(threads.num_threads() == 1 && iteration == (labHorizon.active ? 17 : 15) && !c.inside);
    c.inside = true;
    const int initiative = labInitiative;
    const auto recheck = labRootRecheck;
    const u64 before = nodes;
    RootMoves parent;
    parent.swap(rootMoves);
    std::vector<const RootMove*> ranked;
    for (const auto& rm : parent)
        ranked.push_back(&rm);
    std::stable_sort(ranked.begin() + 2, ranked.end(), [](const auto* a, const auto* b) {
        return a->effort > b->effort;
    });

    auto reset = [&]() {
        tt.clear_serial();
        tt.new_search();
        clear();
        accumulatorStack.reset();
        nmpMinPly = 0;
        bestMoveChanges = 0;
    };
    rootPos.use_lab_natural_clock(false);
    rootPos.use_lab_tension(false);
    auto forecast = [&](auto& b, u64& tested) {
        rootMoves.clear();
        for (Move m : MoveList<LEGAL>(rootPos))
            rootMoves.emplace_back(m);
        if (!rootMoves.empty())
        {
            reset();
            // Draw jitter and tie breaking use the node count relative to
            // this child. Restore the full sum before the next main PV.
            nodes = 0;
            rootDepth = 0;
            iterative_deepening(true);
            b.nodes = nodes;
            if (!threads.stop && rootDepth == 14)
            {
                b.reply = rootMoves.front().pv[0];
                ++tested;
            }
        }
        c.nodes += 1 + b.nodes;
    };
    for (const auto* rm : ranked)
    {
        if (c.targets == c.branches.size() || threads.stop)
            break;
        auto& b = c.branches[c.targets++];
        b.move = rm->pv[0];
        StateInfo st;
        rootPos.do_move(b.move, st);
        forecast(b, c.tested);
        if (labHorizon.active && b.reply && !threads.stop)
        {
            // Copy the moves before forecasting another child reuses rootMoves.
            auto second = [&](const auto& pv) {
                return pv.size() >= 2 && pv[0] == b.reply ? pv[1] : Move::none();
            };
            const std::array<Move, 3> tries = {
              c.targets <= 2 && !rm->is_inexact() && rm->pv.size() >= 3 && rm->pv[1] == b.reply
                ? rm->pv[2] : Move::none(),
              second(rootMoves.front().pv), second(rootMoves.front().previousPV)};
            StateInfo replyState, followState;
            rootPos.do_move(b.reply, replyState);
            ++c.nodes;
            usize count = 0;
            for (Move follow : tries)
            {
                if (threads.stop || count == b.tails.size())
                    break;
                if (!follow || follow == b.tails[0].move || !rootPos.pseudo_legal(follow)
                    || !rootPos.legal(follow))
                    continue;
                auto& tail = b.tails[count++];
                tail.move = follow;
                rootPos.do_move(follow, followState);
                forecast(tail, labHorizon.tested);
                rootPos.undo_move(follow);
            }
            rootPos.undo_move(b.reply);
        }
        rootPos.undo_move(b.move);
    }
    rootMoves.swap(parent);
    rootPos.use_lab_natural_clock(true);
    rootPos.use_lab_tension(true);
    reset();
    lowPlyHistory.fill(99);
    for (Color color : {WHITE, BLACK})
        for (int i = 0; i < UINT_16_HISTORY_SIZE; ++i)
            mainHistory[color][i] = mainHistory[color][i] * 747 / 1024;
    rootDepth = iteration;
    labInitiative = initiative;
    labRootRecheck = recheck;
    labRootLmr = {};
    nodes = before + c.nodes;
    c.inside = false;
}


void Search::Worker::do_move(Position& pos, const Move move, StateInfo& st, Stack* const ss) {
    do_move(pos, move, st, pos.gives_check(move), pos.capture(move), ss);
}

void Search::Worker::do_move(Position&    pos,
                             const Move   move,
                             StateInfo&   st,
                             const bool   givesCheck,
                             const bool   capture,
                             Stack* const ss) {
    // prefetch_key() does not model castling, en passant or promotion exactly.
    // The correction-history prefetches also approximate castling and promotion.
    // For these rare moves the prefetches land on unused lines.
    prefetch(tt.first_entry(pos.prefetch_key(move)));

    if (ss != nullptr)
    {
        const Piece  pc = pos.moved_piece(move);
        const Square to = move.to_sq();

        prefetch(&(*(ss - 1)->continuationCorrectionHistory)[pc][to]);
        prefetch(&(*(ss - 3)->continuationCorrectionHistory)[pc][to]);
        prefetch(&(*(ss - 5)->continuationCorrectionHistory)[pc][to]);
    }

    ++nodes;

    Dirties& dirties = accumulatorStack.push();
    pos.do_move(move, st, givesCheck, dirties, &tt, &sharedHistory);

    if (ss != nullptr)
    {
        auto& dirtyPiece = dirties.dirtyPiece;
        ss->currentMove  = move;
        ss->continuationHistory =
          &continuationHistory[ss->inCheck][capture][dirtyPiece.pc][move.to_sq()];
        ss->continuationCorrectionHistory =
          &continuationCorrectionHistory[dirtyPiece.pc][move.to_sq()];
    }
}

void Search::Worker::do_null_move(Position& pos, StateInfo& st, Stack* const ss) {
    pos.do_null_move(st);
    ss->currentMove                   = Move::null();
    ss->continuationHistory           = &continuationHistory[0][0][NO_PIECE][0];
    ss->continuationCorrectionHistory = &continuationCorrectionHistory[NO_PIECE][0];
}

void Search::Worker::undo_move(Position& pos, const Move move) {
    pos.undo_move(move);
    accumulatorStack.pop();
}

void Search::Worker::undo_null_move(Position& pos) { pos.undo_null_move(); }


// Reset histories, usually before a new game
void Search::Worker::clear() {
    mainHistory.fill(-5);
    captureHistory.fill(-604);

    // Each thread clears its part of the dynamically-sized shared histories.
    // The constant-size continuation history is initialized by thread 0 of each NUMA node.
    sharedHistory.correctionHistory.clear_range(-6, numaThreadIdx, numaTotal);
    sharedHistory.pawnHistory.clear_range(-1262, numaThreadIdx, numaTotal);

    if (numaThreadIdx == 0)
        for (bool inCheck : {false, true})
            for (StatsType c : {NoCaptures, Captures})
                for (auto& to : continuationHistory[inCheck][c])
                    for (auto& h : to)
                        h.fill(-440);

    ttMoveHistory = 0;

    for (auto& to : continuationCorrectionHistory)
        for (auto& h : to)
            h.fill(7);

    refreshTable.clear(network[numaAccessToken]);
}


// Hash both armies jointly. Contact is a property of the last real move
// and the current occupancy, including cannon screens and horse legs.
Key Search::Worker::Lagged::shape(const Position& pos, Move last) {
    const Color us = pos.side_to_move();
    const Square sq = last.to_sq();
    const PieceType pt = type_of(pos.piece_on(sq));
    const bool contact = (pt == ROOK || pt == KNIGHT || pt == CANNON)
                      && (Attacks::attacks_bb(pt, sq, pos.pieces()) & pos.pieces(us, ROOK, KNIGHT, CANNON));
    Key tag = 2 * int(us) + int(contact);
    for (Color c : {WHITE, BLACK})
    {
        tag = 128 * tag + int(pos.king_square(c));
        tag = 3 * tag + pos.count<ROOK>(c);
        tag = 3 * tag + pos.count<KNIGHT>(c);
        tag = 3 * tag + pos.count<CANNON>(c);
        tag = 3 * tag + pos.count<ADVISOR>(c);
        tag = 3 * tag + pos.count<BISHOP>(c);
    }
    return pos.pawn_key() ^ make_key(tag);
}

// Swap only at the iteration boundary, never between PVs or retries.
// Stale entries are discarded even when there is no new observation.
void Search::Worker::Lagged::publish() {
    for (auto& b : *bank)
    {
        auto& f = b.read;
        f = b.write;
        b.write = {};
        if (f.n >= 3 && (f.sum > 0 ? f.up : f.n - f.up) * 4 >= 3 * f.n)
        {
            f.change = std::clamp(f.sum / (2 * f.n + 4), -40, 40);
            published += f.change != 0;
        }
    }
}

void Search::Worker::Lagged::learn(const Position& pos, const Stack* ss, Value base,
                                  Value result, Bound bound) {
    const Move last = (ss - 1)->currentMove;
    if (!last.is_ok() || pos.captured_piece() || std::abs(base) > 432 || result == base
        || (bound == BOUND_LOWER && result < base) || (bound == BOUND_UPPER && result > base))
        return;

    const Key key = shape(pos, last);
    auto& b = (*bank)[key >> 53];
    auto& f = b.write;
    if ((f.n && f.key != key) || f.n >= int(b.positions.size()))
        return;
    const Key board = pos.pawn_key() ^ pos.non_pawn_key(WHITE) ^ pos.non_pawn_key(BLACK);
    for (int i = 0; i < f.n; ++i)
        if (b.positions[i] == board)
            return;
    f.key = key;
    b.positions[f.n++] = board;
    f.up += result > base;
    f.sum += std::clamp(result - base, -128, 128);
    lower += bound == BOUND_LOWER;
    upper += bound == BOUND_UPPER;
    exact += bound == BOUND_EXACT;
}

Value Search::Worker::Lagged::apply(const Position& pos, const Stack* ss, Value base,
                                    Depth iteration, bool qs) {
    const Move last = (ss - 1)->currentMove;
    if (iteration < 9 || iteration > 17 || !ss->ply || !last.is_ok()
        || pos.captured_piece() || std::abs(base) > 432)
        return base;
    const Key key = shape(pos, last);
    const auto& f = (*bank)[key >> 53].read;
    if (f.key != key || !f.change)
        return base;

    const Value adjusted = base + f.change;
    // Use nonnegative wire values throughout, including the signed first sample.
    if (!tested)
    {
        firstDepth = iteration;
        firstN = f.n;
        firstUp = f.up;
        firstSum = 2048 + f.sum;
        firstFrom = 512 + base;
        firstTo = 512 + adjusted;
    }
    ++tested;
    positive += f.change > 0;
    rise += std::max(0, f.change);
    fall += std::max(0, -f.change);
    qhits += qs;
    odd += ss->ply & 1;
    before += 512 + base;
    after += 512 + adjusted;
    return adjusted;
}

Key Search::Worker::plan_key(const Position& pos, int ply) const {
    if (labScarce.marked)
        return pos.search_key() ^ LAB_SCARCE_KEY;
    // The position between conditional replies has a different minimax
    // objective than an identical board reached deeper in the search.
    if (labHorizon.tested && rootDepth == 17 && (ply == 1 || ply == 2))
        return pos.search_key() ^ make_key(0x4C6162506C616E00ULL + u64(ply));
    return pos.search_key();
}


// Main search function for both PV and non-PV nodes
template<NodeType nodeType>
Value Search::Worker::search(
  Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, const bool cutNode, int pathCost) {

    constexpr bool PvNode   = nodeType != NonPV;
    constexpr bool rootNode = nodeType == Root;
    const bool     allNode  = !(PvNode || cutNode);
    const bool finalRootCall = rootNode && rootDepth == limits.depth;

    assert(rootDepth);
    // Do not tune these values. They are not intended for playing strength.
    const bool seekMate =
      std::abs(rootMoves[pvIdx].score) >= 750 + 220000 / (rootDepth * rootDepth);

    // Dive into quiescence search when the depth reaches zero
    if (depth <= 0)
        return qsearch<PvNode ? PV : NonPV>(pos, ss, alpha, beta, labQuietChecks.enabled);

    // Limit the depth if extensions made it too large
    depth = std::min(depth, MAX_PLY - 1);

    assert(-VALUE_INFINITE <= alpha && alpha < beta && beta <= VALUE_INFINITE);
    assert(PvNode || (alpha == beta - 1));
    assert(0 < depth && depth < MAX_PLY);
    assert(!(PvNode && cutNode));

    PVMoves   pv;
    StateInfo st;

    Key   posKey;
    Move  move, excludedMove, bestMove;
    Depth extension, newDepth;
    Value bestValue, value, eval, maxValue, probCutBeta;
    bool  givesCheck, improving, priorCapture, opponentWorsening;
    bool  capture, ttCapture;
    bool  unsupported = false;
    int   priorReduction;
    Piece movedPiece;

    SearchedList capturesSearched;
    SearchedList quietsSearched;

    // Step 1. Initialize node
    ss->inCheck   = bool(pos.checkers());
    priorCapture  = pos.captured_piece();
    Color us      = pos.side_to_move();
    ss->moveCount = 0;
    bestValue     = -VALUE_INFINITE;
    maxValue      = VALUE_INFINITE;

    ss->followPV = rootNode
                || ((ss - 1)->followPV
                    && (static_cast<usize>(ss->ply - 1) < lastIterationIdxPV.size()
                        && (ss - 1)->currentMove == lastIterationIdxPV[ss->ply - 1]));

    // Check for the available remaining time
    if (is_mainthread())
        main_manager()->check_time(*this);

    // Used to send selDepth info to GUI (selDepth counts from 1, ply from 0)
    if (PvNode && selDepth < ss->ply + 1)
        selDepth = ss->ply + 1;

    if (!rootNode)
    {
        // Step 2. Check for aborted search or repetition
        Value result = VALUE_NONE;
        if (pos.rule_judge(result, ss->ply))
            return result == VALUE_DRAW ? value_draw(nodes) : result;
        if (result != VALUE_NONE)
        {
            assert(result != VALUE_DRAW);

            // 2 fold result is mate for us, the only chance for the opponent is to get a draw
            // We can guarantee to get at least a draw score during searching for that line
            if (result > VALUE_DRAW)
                alpha = std::max(alpha, VALUE_DRAW - 1);
            // 2 fold result is mated for us, the only chance for us is to get a draw
            // We can guarantee to get no more than a draw score during searching for that line
            else
                beta = std::min(beta, VALUE_DRAW + 1);
        }

        if (threads.stop.load(std::memory_order_relaxed) || ss->ply >= MAX_PLY)
            return (ss->ply >= MAX_PLY && !ss->inCheck) ? evaluate(pos) : value_draw(nodes);

        // Step 3. Mate distance pruning. Even if we mate at the next move our score
        // would be at best mate_in(ss->ply + 1), but if alpha is already bigger because
        // a shorter mate was found upward in the tree then there is no need to search
        // because we will never beat the current alpha. Equal and opposite logic applies
        // when being mated. In either case, return a fail-high score.
        alpha = std::max(mated_in(ss->ply), alpha);
        beta  = std::min(mate_in(ss->ply + 1), beta);
        if (alpha >= beta)
            return alpha;

        // This memo belongs exclusively to the exact path one step below
        // the final root. The normal repetition and mate-distance tests
        // precede its use. No value is cached under a general position key.
        if (PvNode && ss->ply == 1 && labRelay.ready && rootDepth == 17 && depth == 16)
            for (const auto& b : labRelay.paths)
                if (b.move == (ss - 1)->currentMove)
                {
                    assert(PvNode && b.reply && !b.tail.empty() && pvIdx <= 1);
                    ss->pv->update(b.reply, &b.tail);
                    selDepth = std::max(selDepth, b.selective + 2);
                    ++labRelay.hits;
                    ++(pvIdx ? labRelay.second : labRelay.first);
                    return -b.value;
                }
    }

    assert(0 <= ss->ply && ss->ply < MAX_PLY);

    Square prevSq  = ((ss - 1)->currentMove).is_ok() ? ((ss - 1)->currentMove).to_sq() : SQ_NONE;
    bestMove       = Move::none();
    priorReduction = (ss - 1)->reduction;
    (ss - 1)->reduction        = 0;
    ss->statScore              = 0;
    (ss + 2)->cutoffCnt        = 0;
    (ss + 1)->priorNMPFailHigh = 0;

    const auto correctionValue = correction_value(*this, pos, ss);

    // Step 4. Transposition table lookup
    excludedMove                   = ss->excludedMove;
    posKey                         = plan_key(pos, ss->ply);
    if (rootNode && labConditional.tested && rootDepth >= 15)
        posKey ^= make_key(0x4C6162436F6E6401ULL);
    auto [ttHit, ttData, ttWriter] = tt.probe(posKey);

    ss->ttHit    = ttHit;
    ttData.move  = rootNode ? rootMoves[pvIdx].pv[0] : ttHit ? ttData.move : Move::none();
    ttData.value = ttHit ? value_from_tt(ttData.value, ss->ply, pos.draw_clock_headroom()) : VALUE_NONE;
    ss->ttPv     = excludedMove ? ss->ttPv : PvNode || (ttHit && ttData.is_pv);
    ttCapture    = ttData.move && pos.capture(ttData.move);

    // Step 5. Static evaluation of the position
    Value unadjustedStaticEval = VALUE_NONE;
    auto calibrated = [&]() {
        Value base = to_corrected_static_eval(unadjustedStaticEval, correctionValue);
        return labLagged.bank ? labLagged.apply(pos, ss, base, rootDepth, false) : base;
    };

    // Skip early pruning when in check
    if (ss->inCheck)
        ss->staticEval = eval = (ss - 2)->staticEval;
    else if (excludedMove)
        unadjustedStaticEval = eval = ss->staticEval;
    else if (ss->ttHit)
    {
        // Never assume anything about values stored in TT
        unadjustedStaticEval = ttData.eval;
        if (!is_valid(unadjustedStaticEval))
            unadjustedStaticEval = evaluate(pos);

        ss->staticEval = eval = calibrated();

        // ttValue can be used as a better position evaluation
        if (is_valid(ttData.value)
            && (ttData.bound & (ttData.value > eval ? BOUND_LOWER : BOUND_UPPER)))
            eval = ttData.value;
    }
    else
    {
        unadjustedStaticEval = evaluate(pos);
        ss->staticEval = eval = calibrated();

        // Static evaluation is saved as it was before adjustment by correction history
        ttWriter.write(posKey, VALUE_NONE, ss->ttPv, BOUND_NONE, DEPTH_UNSEARCHED, Move::none(),
                       unadjustedStaticEval, tt.generation());
    }

    // The normal terminal, repetition and mate-distance checks above still
    // apply. Never cache a reply-conditioned bound at an adversarial node.
    if constexpr (!rootNode)
        if (rootDepth >= 15 && labConditional.tested && depth >= 2 && !excludedMove
            && (ss->ply == 1 || (ss->ply == 3 && labHorizon.tested)))
            for (const auto& b : labConditional.branches)
            {
                const bool next = ss->ply == 3;
                Move response = Move::none();
                if (!next && b.move == (ss - 1)->currentMove)
                    response = b.reply;
                else if (next && b.move == (ss - 3)->currentMove && b.reply == (ss - 2)->currentMove)
                    for (const auto& t : b.tails)
                        if (t.move == (ss - 1)->currentMove)
                            response = t.reply;
                if (response && pos.pseudo_legal(response) && pos.legal(response))
                {
                    ++(next ? labHorizon.visits : labConditional.visits);
                    const Stack saved = *ss;
                    ss->moveCount = 1;
                    ss->reduction = 0;
                    if (PvNode)
                        (ss + 1)->pv = &pv;
                    do_move(pos, response, st, ss);
                    value = -search<PvNode ? PV : NonPV>(pos, ss + 1, -beta, -alpha, depth - 1,
                                                         !PvNode && !cutNode);
                    undo_move(pos, response);
                    if (threads.stop)
                        return VALUE_ZERO;
                    if (is_decisive(value))
                    {
                        // A conditional mate must not be reported as forced.
                        ++(next ? labHorizon.fallback : labConditional.fallback);
                        *ss = saved;
                        pv.clear();
                        break;
                    }
                    if (PvNode)
                        ss->pv->update(response, &pv);
                    ++(next ? labHorizon.used : labConditional.used);
                    (next ? labHorizon.full : labConditional.full) += PvNode;
                    return value;
                }
            }

    // Set up the improving flag, which is true if current static evaluation is
    // bigger than the previous static evaluation at our turn (if we were in
    // check at our previous move we go back until we weren't in check) and is
    // false otherwise. The improving flag is used in various pruning heuristics.
    // Similarly, opponentWorsening is true if our static evaluation is better
    // for us than at the last ply.
    improving         = ss->staticEval > (ss - 2)->staticEval;
    opponentWorsening = ss->staticEval > -(ss - 1)->staticEval;

    // A classical PVS core in the last iteration. The caller passes the
    // cost by value. All ordinary recursive calls default to outside (4).
    const int inherited = rootNode ? 0 : pathCost;
    const bool core = labLattice.active && rootDepth == 17 && ss->ply < 7 && inherited <= 3;
    if (core)
    {
        assert(!excludedMove && depth == 17 - ss->ply);
        labLattice.starts += rootNode;
        goto moves_loop;
    }

    // Hindsight adjustment of reductions based on static evaluation difference
    if (priorReduction >= 3 && !opponentWorsening)
        depth++;
    if (priorReduction >= 2 && depth >= 2 && ss->staticEval + (ss - 1)->staticEval > 194)
        depth--;

    // Step 6. At non-PV nodes we check for an early TT cutoff. Note that we
    //         always check the validity of the TT value because of access races.
    if (!PvNode && !excludedMove && is_valid(ttData.value)
        && ttData.depth > depth - (ttData.value <= beta))
    {
        // Case A: TT entry can produce a cutoff
        if ((ttData.bound & (ttData.value >= beta ? BOUND_LOWER : BOUND_UPPER))
            && (cutNode == (ttData.value >= beta) || depth > 5))
        {
            // If the ttMove is quiet, update move sorting heuristics on TT hit
            if (ttData.move && ttData.value >= beta)
            {
                // Bonus for a quiet ttMove that fails high
                if (!ttCapture)
                    update_quiet_histories(pos, ss, *this, ttData.move, 127 * depth);

                // Extra penalty for early quiet moves of the previous ply
                if (prevSq != SQ_NONE && (ss - 1)->moveCount < 3 && !priorCapture)
                    update_continuation_histories(ss - 1, pos.piece_on(prevSq), prevSq, -2222);
            }

            // Partial workaround for the graph history interaction problem.
            // Near the draw limit don't produce transposition table cutoffs.
            if (pos.draw_clock_headroom() > 4)
            {
                if (depth >= 7 && ttData.move && pos.pseudo_legal(ttData.move)
                    && pos.legal(ttData.move) && !is_decisive(ttData.value))
                {
                    pos.do_move(ttData.move, st);
                    Key nextPosKey                             = plan_key(pos, ss->ply + 1);
                    auto [ttHitNext, ttDataNext, ttWriterNext] = tt.probe(nextPosKey);
                    pos.undo_move(ttData.move);

                    // Check that the ttValue after the tt move would also trigger a cutoff
                    if (!is_valid(ttDataNext.value))
                        return ttData.value;

                    if ((ttData.value >= beta) == (-ttDataNext.value >= beta))
                        return ttData.value;
                }
                else
                    return ttData.value;
            }
        }
        // Case B: No cutoff, but depth was sufficient, so the bound points the wrong way.
        else if (depth > 5)
        {
            assert(!(ttData.bound & (ttData.value >= beta ? BOUND_LOWER : BOUND_UPPER)));

            // If such a mismatch is the only reason cutoff failed, the TT entry is now useless
            ttWriter.penalize(1);
        }
    }

    if (ss->inCheck)
        goto moves_loop;

    // Use static evaluation difference to improve quiet move ordering
    if (((ss - 1)->currentMove).is_ok() && !(ss - 1)->inCheck && !priorCapture)
    {
        int evalDiff = std::clamp(-int((ss - 1)->staticEval + ss->staticEval), -109, 185) + 35;
        mainHistory[~us][((ss - 1)->currentMove).raw()] << evalDiff * 13;
        if (!ttHit && type_of(pos.piece_on(prevSq)) != PAWN)
            sharedHistory.pawn_entry(pos)[pos.piece_on(prevSq)][prevSq] << evalDiff * 12;
    }

    // Step 8. Razoring
    // If eval is really low, skip search entirely and return the qsearch value
    if (allNode && eval < alpha - 511 * depth && !seekMate)
        return qsearch<NonPV>(pos, ss, alpha, beta);

    // Step 9. Futility pruning: child node
    // The depth condition is important for mate finding. It should NOT be tuned.
    if (!ss->ttPv && depth < (seekMate ? 6 : 15) && eval >= beta && (!ttData.move || ttCapture)
        && !is_loss(beta) && !is_win(eval))
    {
        Value futilityMult = std::min(41 + depth * 4, 127);
        futilityMult -= 33 * !ss->ttHit;

        Value futilityMargin = futilityMult * depth
                             - (2500 * improving + 333 * opponentWorsening) * futilityMult / 1024
                             + std::abs(correctionValue) / 133448;

        if (eval - futilityMargin >= beta)
            return (718 * beta + 306 * eval) / 1024;
    }

    // Step 10. Null move search with verification search
    if (cutNode && !labWitness.inside
        && ss->staticEval + 50 * ss->priorNMPFailHigh >= beta - 8 * depth - 51 * improving + 188
        && !excludedMove && pos.major_material(us) && ss->ply >= nmpMinPly && beta >= -2000
        && (!pos.uses_lab_natural_clock() || pos.draw_clock_headroom() > depth))
    {
        assert((ss - 1)->currentMove != Move::null());

        // Null move dynamic reduction based on depth
        Depth R = 8 + depth / 3 + std::max((ss->staticEval - beta) / 282, 0);
        do_null_move(pos, st, ss);

        Value nullValue = -search<NonPV>(pos, ss + 1, -beta, -beta + 1, depth - R, false);

        undo_null_move(pos);

        // Do not return unproven mate
        if (nullValue >= beta && !is_win(nullValue))
        {
            // A pass is not a legal move. For marginal lower bounds, require
            // a real move to clear the same window before trusting the pass.
            // Never nest this in the original deep verification.
            if (labWitness.active && !nmpMinPly && rootDepth >= 12 && labWitness.used < 48
                && depth >= 5 && depth <= 14 && std::abs(beta) <= 320 && nullValue - beta <= 128)
            {
                const Value supported = legal_support(pos, ss, beta, depth, ttData.move);
                if (threads.stop)
                    return VALUE_ZERO;
                if (supported >= beta)
                {
                    ++ss->priorNMPFailHigh;
                    labWitness.clipped += supported < nullValue;
                    return std::min(nullValue, supported);
                }

                // A failed scout is not an upper bound. Resume legal move
                // expansion without letting another speculative cut replace it.
                unsupported = true;
                improving |= ss->staticEval >= beta;
                goto moves_loop;
            }
            if (nmpMinPly || depth < 15)
            {
                ++ss->priorNMPFailHigh;
                return nullValue;
            }

            // Recursive verification is not allowed
            assert(!nmpMinPly);

            // Do verification search at high depths, with null move pruning
            // disabled until ply exceeds nmpMinPly.
            nmpMinPly = ss->ply + 3 * (depth - R) / 4;

            Value v = search<NonPV>(pos, ss, beta - 1, beta, depth - R, false);

            nmpMinPly = 0;

            if (v >= beta)
            {
                ++ss->priorNMPFailHigh;
                return nullValue;
            }
        }
    }

    improving |= ss->staticEval >= beta;

    // Step 11. Internal iterative reductions
    // At sufficient depth, reduce depth for PV/Cut nodes without a TTMove.
    // (*Scaler) Making IIR more aggressive scales poorly.
    if (!ss->followPV && !allNode && depth >= 6 && !ttData.move)
        depth--;

    // Step 12. ProbCut
    // If we have a good enough capture (or queen promotion) and a reduced search
    // returns a value much above beta, we can (almost) safely prune the previous move.
    probCutBeta = beta + 252 - 66 * improving;
    if (depth >= 3 && !is_decisive(beta) && !(is_valid(ttData.value) && ttData.value < probCutBeta))
    {
        assert(probCutBeta < VALUE_INFINITE && probCutBeta > beta);

        MovePicker mp(pos, ttData.move, probCutBeta - ss->staticEval, &captureHistory);
        Depth      probCutDepth = depth - (improving ? 5 : 3);

        while ((move = mp.next_move()) != Move::none())
        {
            assert(move.is_ok());

            if (move == excludedMove || !pos.legal(move))
                continue;

            capture = pos.capture(move);
            assert(capture);

            do_move(pos, move, st, pos.gives_check(move), capture, ss);
            // Perform a preliminary qsearch to verify that the move holds
            value = -qsearch<NonPV>(pos, ss + 1, -probCutBeta, -probCutBeta + 1);

            // If the qsearch held, perform the regular search
            if (value >= probCutBeta && probCutDepth > 0)
                value = -search<NonPV>(pos, ss + 1, -probCutBeta, -probCutBeta + 1, probCutDepth,
                                       !cutNode);

            undo_move(pos, move);

            if (value >= probCutBeta)
            {
                // Save ProbCut data into transposition table
                ttWriter.write(posKey, value_to_tt(value, ss->ply), ss->ttPv, BOUND_LOWER,
                               probCutDepth + 1, move, unadjustedStaticEval, tt.generation());

                if (!is_decisive(value))
                    return value - (probCutBeta - beta);
            }
        }
    }

moves_loop:  // When in check, search starts here

    // Step 13. A small ProbCut idea
    probCutBeta = beta + 470;
    if (!core && !unsupported && (ttData.bound & BOUND_LOWER) && ttData.depth >= depth - 4 && ttData.value >= probCutBeta
        && !is_decisive(beta) && is_valid(ttData.value) && !is_decisive(ttData.value))
        return probCutBeta;

    const PieceToHistory* contHist[] = {
      (ss - 1)->continuationHistory, (ss - 2)->continuationHistory, (ss - 3)->continuationHistory,
      (ss - 4)->continuationHistory, (ss - 5)->continuationHistory, (ss - 6)->continuationHistory};


    const bool orderAttack = (labFocus & 2) && PvNode && !ss->inCheck && ss->ply <= 4
                          && ss->ply % 2 == 0 && depth >= 5 && Lab::major_count(pos) > 4;
    labOrderNodes += orderAttack;
    MovePicker mp(pos, ttData.move, depth, &mainHistory, &lowPlyHistory, &captureHistory, contHist,
                  &sharedHistory, ss->ply, false, orderAttack);

    value = bestValue;

    int moveCount = 0;

    // Only count an actual promotion over a different legal root move, not
    // an already second candidate, a filtered move, or a window retry.
    Move displaced = Move::none();
    bool inserted = false;
    bool replyPair = false;
    Move challenger = Move::none();

    // An upper bound from a reduced fail-low can hide a refutation. Defer
    // the challenge until every other sibling has had its normal chance.
    struct Nominee {
        Move move = Move::none();
        Value score = -VALUE_INFINITE;
        Depth scout = 0, full = 0;
        int rank = 0, stat = 0;
        bool replaced = false;
    } nominee;
    const bool nominate = !PvNode && labEncore.active && !labEncore.inside && !excludedMove
                       && rootDepth >= 12 && rootDepth <= 17 && pvIdx < 2
                       && ss->ply >= 1 && ss->ply <= 10 && !is_decisive(alpha) && !is_decisive(beta);

    // Step 14. Loop through all pseudo-legal moves until no moves remain
    // or a beta cutoff occurs.
    while ((move = rootNode && displaced ? std::exchange(displaced, Move::none()) : mp.next_move())
           != Move::none())
    {
        assert(move.is_ok());

        if (move == excludedMove)
            continue;

        // Check for legality
        if (!pos.legal(move))
            continue;

        // At root obey the "searchmoves" option and skip moves not listed in Root Move List.
        // In MultiPV mode we also skip PV moves that have been already searched.
        if (rootNode && !std::count(rootMoves.begin() + pvIdx, rootMoves.begin() + pvLast, move))
            continue;

        if constexpr (rootNode)
        {
            // Both moves were legal members of the same immutable root set.
            // Return the displaced move next, skip the challenger when it
            // comes up naturally. A new leader on a retry takes precedence.
            if (inserted && move == labRival.challenger)
                continue;
            if (pvIdx == 0 && moveCount == 1 && labRival.challenger
                && ttData.move == labRival.leader && move != labRival.challenger)
            {
                displaced = std::exchange(move, labRival.challenger);
                inserted = true;
                if (!std::exchange(labRival.seen, true))
                    ++labRival.tested;
            }
        }

        ss->moveCount = ++moveCount;

        // Legal rank costs floor(log2(rank)), saturating just outside
        // the budget. The fringe still competes under normal selectivity.
        const int charge = moveCount == 1 ? 0 : moveCount < 4 ? 1 : moveCount < 8 ? 2
                                                 : moveCount < 16 ? 3 : 4;
        const bool protectedEdge = core && inherited + charge <= 3;
        const int nextCost = protectedEdge ? inherited + charge : 4;

        if (rootNode && is_mainthread() && !labConditional.inside && !labRelay.inside
            && nodes > NODES_LIMIT_OUTPUT)
            main_manager()->updates.onIter({depth, UCIEngine::move(move), moveCount + pvIdx});
        if (PvNode)
            (ss + 1)->pv = nullptr;

        extension  = 0;
        capture    = pos.capture(move);
        movedPiece = pos.moved_piece(move);
        givesCheck = pos.gives_check(move);

        // Calculate new depth for this move
        newDepth = depth - 1;

        int r = reduction(improving, depth, moveCount);

        // Decrease reduction for PvNodes
        if (PvNode)
            r -= 512;

        // Increase reduction for ttPv nodes
        // (*Scaler) Larger values scale well.
        if (ss->ttPv)
            r += 923;

        // Keep a small comparable set on both sides of the principal variation.
        // A retry does not replenish the lane. Test membership by move because
        // preceding iterations and aspiration retries may permute the root list.
        bool contest = false;
        if constexpr (PvNode)
            if (labCanopy.active && rootDepth >= 15 && rootDepth <= 17 && pvIdx < 2
                && ss->ply <= 6 && depth >= 5 && !excludedMove && moveCount >= 2
                && labCanopy.used < 64)
            {
                contest = moveCount <= 4;
                if constexpr (rootNode)
                    if (!contest)
                    {
                        const auto it = std::find(rootMoves.begin(), rootMoves.end(), move);
                        contest = it != rootMoves.end() && it->previousScoreExact;
                    }
            }

        // Step 15. Pruning at shallow depths.
        // Depth conditions are important for mate finding.
        if (!protectedEdge && !contest && !rootNode && pos.major_material(us) && !is_loss(bestValue))
        {
            // Skip quiet moves if movecount exceeds our threshold
            if (moveCount >= (3 + depth * depth) / (2 - improving))
                mp.skip_quiet_moves();

            // Reduced depth of the next LMR search
            int lmrDepth = newDepth - r / 1005;

            if (capture || givesCheck)
            {
                Piece capturedPiece = pos.piece_on(move.to_sq());
                int   captHist = captureHistory[movedPiece][move.to_sq()][type_of(capturedPiece)];

                // Futility pruning for captures
                if (!givesCheck && lmrDepth < 19)
                {
                    Value futilityValue = ss->staticEval + 322 + 331 * lmrDepth
                                        + PieceValue[capturedPiece] + 229 * captHist / 1024;

                    if (futilityValue <= alpha)
                        continue;
                }

                // SEE based pruning for captures and checks.
                int margin = 258 * depth + captHist * 34 / 1024;
                if (!pos.see_ge(move, -margin))
                    continue;
            }
            else if (!ss->followPV || !PvNode)
            {
                int history = (*contHist[0])[movedPiece][move.to_sq()]
                            + (*contHist[1])[movedPiece][move.to_sq()]
                            + sharedHistory.pawn_entry(pos)[movedPiece][move.to_sq()];

                // Continuation history based pruning
                if (history < -3020 * depth)
                    continue;

                history += 74 * mainHistory[us][move.raw()] / 32;

                // (*Scaler): Generally, lower divisors scale well
                lmrDepth += history / lmr_divisor(depth);

                Value futilityValue =
                  ss->staticEval + 132 * lmrDepth + 107 * (ss->staticEval > alpha) + 313;

                // Futility pruning: parent node
                // (*Scaler): Generally, more frequent futility pruning scales well
                if (!ss->inCheck && lmrDepth < 10 && futilityValue <= alpha)
                {
                    if (bestValue <= futilityValue && !is_decisive(bestValue)
                        && !is_win(futilityValue))
                        bestValue = futilityValue;
                    continue;
                }

                lmrDepth = std::max(lmrDepth, 0);

                // Prune moves with negative SEE
                if (!pos.see_ge(move, -35 * lmrDepth * lmrDepth))
                    continue;
            }
        }

        bool scarce = false;
        // Step 16. Singular Extensions
        //
        // We check for "only moves": if one move fails high on (alpha, beta) but all
        // others fail low on (alpha-s, beta-s), then that move is singular. Singular
        // moves are extended to better estimate the result of the (putatively)
        // forced line. If it's non-singular, we may do some pruning or reduction.
        //
        // Recursive excluded search is avoided. The `excludedMove` mechanism
        // was historically a hack and remains a bit fragile.
        //
        // (*Scaler) Generally, higher singularBeta (i.e closer to ttValue)
        // and lower extension margins scale well.
        if (!core && !rootNode && move == ttData.move && !excludedMove && depth >= 5 + ss->ttPv
            && is_valid(ttData.value) && !is_decisive(ttData.value) && (ttData.bound & BOUND_LOWER)
            && ttData.depth >= depth - 3 && !is_shuffling(move, ss, pos) && !seekMate)
        {
            Value singularBeta  = ttData.value - (45 + 72 * (ss->ttPv && !PvNode)) * depth / 69;
            Depth singularDepth = newDepth / 2;

            ss->excludedMove = move;
            value = search<NonPV>(pos, ss, singularBeta - 1, singularBeta, singularDepth, cutNode);
            ss->excludedMove = Move::none();

            if (value < singularBeta)
            {
                // Distinguish a difficult quiet defense from a forcing reply.
                // An excluded search is evidence of scarcity, not a proof.
                // A null move changes stack depth but not game_ply().
                scarce = labScarce.active && !labScarce.marked && rootDepth >= 10
                      && depth >= 7 && depth <= 17 && (ss->ply & 1) && ss->ply <= 9
                      && us != pos.lab_tension_side() && !priorCapture && !ss->inCheck
                      && !capture && !givesCheck && pos.game_ply() == labScarce.start + ss->ply;
                int corrValAdj   = std::abs(correctionValue) / 265717;
                int doubleMargin = -3 + 230 * PvNode - 173 * !ttCapture - corrValAdj
                                 - 1079 * ttMoveHistory / 134272 - (ss->ply > rootDepth) * 42;
                int tripleMargin = 106 + 300 * PvNode - 263 * !ttCapture + 94 * ss->ttPv
                                 - corrValAdj - (ss->ply > rootDepth) * 60;

                extension =
                  1 + (value < singularBeta - doubleMargin) + (value < singularBeta - tripleMargin);

                depth++;
            }

            // Multi-cut pruning
            // Our ttMove is assumed to fail high based on the bound of the TT entry,
            // and if after excluding the ttMove with a reduced search we fail high
            // over the original beta, we assume this expected cut-node is not
            // singular (multiple moves fail high), and we can prune the whole
            // subtree by returning a softbound.
            else if (value >= beta && !is_decisive(value))
            {
                ttMoveHistory << -396 - 104 * depth;

                if (!ss->inCheck && value > ss->staticEval)
                {
                    const int bonus =
                      std::clamp(int(value - ss->staticEval) * 660 / 1024,
                                 -CORRECTION_HISTORY_LIMIT / 4, CORRECTION_HISTORY_LIMIT / 4);
                    update_correction_history(pos, ss, *this, bonus);
                }

                return value;
            }

            // Negative extensions
            // If other moves failed high over (ttValue - margin) without the
            // ttMove on a reduced search, but we cannot do multi-cut because
            // (ttValue - margin) is lower than the original beta, we do not know
            // if the ttMove is singular or can do a multi-cut, so we reduce the
            // ttMove in favor of other moves based on some conditions:

            // If the ttMove is assumed to fail high over current beta or
            // if we are on a cutNode
            else if (ttData.value >= beta || cutNode)
                extension = -3;
        }

        // Once per final PV (including all retries), allow a competing defense
        // a normal PV window instead of a reduced scout. Only a D16 finalist
        // qualifies. Prefer its newest different predicted reply; if all agree,
        // challenge with the first quiet alternative that survives pruning.
        bool verifyReply = false;
        if constexpr (nodeType == PV)
            if (labReply.active && ss->ply == 1 && rootDepth == 17 && !excludedMove
                && depth >= 8 && pvIdx < 2 && !labReply.used[pvIdx])
            {
                if (moveCount == 1)
                {
                    const auto& prior = labReply.prior;
                    const Move origin = (ss - 1)->currentMove;
                    replyPair = prior[6].root == origin || prior[7].root == origin;
                    for (int j = 7; replyPair && j >= 0; --j)
                        if (prior[j].root == origin && prior[j].reply != move)
                        {
                            challenger = prior[j].reply;
                            break;
                        }
                }
                else if (replyPair && (challenger ? move == challenger : !capture && !givesCheck))
                {
                    verifyReply = labReply.used[pvIdx] = true;
                    ++labReply.tested;
                    labReply.alternate += challenger != Move::none();
                }
            }
        u64 nodeCount = rootNode || verifyReply || contest || scarce ? u64(nodes) : 0;

        // SEE is defined on the parent. Do not extend an already full-depth move.
        const bool spareLatePly = labEndgame && PvNode && ss->ply < 6 && !ss->inCheck
                               && !capture && depth >= 2 && moveCount > 1 && pos.see_ge(move);
        int threat = 0;
        if (labThreat.active && PvNode && rootDepth >= 5 && depth >= 5 && moveCount > 1
            && ss->ply <= 4 && ss->ply % 2 == 0 && !ss->inCheck && !givesCheck && !capture
            && Lab::major_count(pos) > 4)
        {
            threat = quiet_threat(pos, move, us, type_of(movedPiece));
            labThreat.eligible += threat != 0;
        }
        const bool openContact = labOpenContact.active && PvNode && rootDepth >= 5 && depth >= 5
                              && moveCount > 1 && ss->ply <= 4 && ss->ply % 2 == 0 && !ss->inCheck
                              && !givesCheck && !capture && Lab::major_count(pos) > 4
                              && opens_contact(pos, move, us, type_of(movedPiece));
        if (openContact)
            ++labOpenContact.eligible;

        // Step 17. Make the move
        // The whole scout / research sequence for this edge gets one mark.
        // Sibling moves, including the alternatives above, do not inherit it.
        if (scarce)
        {
            auto& r = labScarce;
            assert(!r.marked);
            r.marked = true;
            ++r.tested;
            r.pv += PvNode;
            r.front += ss->ply == 1;
            r.plies += ss->ply;
            r.depths += newDepth + 1;  // Original depth before the singular extension
        }
        do_move(pos, move, st, givesCheck, capture, ss);

        // Add extension to new depth
        newDepth += extension;

        // Step 18. Compute and apply late moves reductions/extensions (LMR)

        // Decrease reduction for PvNodes (*Scaler)
        if (ss->ttPv)
            r -= 2357 + PvNode * 959 + (ttData.value > alpha) * 1114
               + (ttData.depth >= depth) * (1136 + cutNode * 920);

        // Base reduction offset to compensate for other tweaks
        r += 858;

        r -= moveCount * 64;
        r -= std::abs(correctionValue) / 30382;

        // Increase reduction for cut nodes
        if (cutNode)
            r += 3226 + 1036 * !ttData.move;

        // Increase reduction if ttMove is a capture
        if (ttCapture)
            r += 1553;

        // Increase reduction if next ply has a lot of fail high
        if ((ss + 1)->cutoffCnt > 1)
            r += 259 + 1019 * ((ss + 1)->cutoffCnt > 2) + 1014 * allNode;

        // For first picked move (ttMove) reduce reduction
        else if (move == ttData.move)
            r -= 2711;

        if (capture)
            ss->statScore = 962 * int(PieceValue[pos.captured_piece()]) / 128
                          + captureHistory[movedPiece][move.to_sq()][type_of(pos.captured_piece())];
        else
            ss->statScore =
              (2044 * mainHistory[us][move.raw()] + 1142 * (*contHist[0])[movedPiece][move.to_sq()]
               + 1020 * (*contHist[1])[movedPiece][move.to_sq()])
              / 1024;

        // Decrease/increase reduction for moves with a good/bad history
        r -= ss->statScore * 956 / 8192;

        if (!capture && !is_decisive(alpha))
            r += 3 * std::clamp(alpha - eval, -65, 92);

        // Scale up reductions for expected ALL nodes
        if (allNode)
            r += r * 254 / (256 * depth + 255);

        // Give late attacking candidates a less reduced first look. Only at
        // our first three PV turns, never extend beyond the unreduced search.
        // No move bonus is added to the evaluated or reported PV scores.
        if (PvNode && labInitiative && ss->ply <= 4 && ss->ply % 2 == 0 && depth >= 5
            && newDepth >= 2 && moveCount > 1 && !ss->inCheck && !capture && r >= 2048)
        {
            PieceType pt = type_of(movedPiece);
            bool enters = (pt == ROOK || pt == KNIGHT || pt == CANNON || pt == PAWN)
                       && (HalfBB[us] & move.from_sq()) && (HalfBB[~us] & move.to_sq());
            if (givesCheck || enters)
                // The PV-node term below adds one ply back.
                r = std::max(1024, r - 1024 * labInitiative);
        }

        // Apply the computed LMR
        const bool relayPath = rootNode && labRelay.ready && finalRootCall;
        if (protectedEdge)
        {
            auto& l = labLattice;
            ++l.tested;
            ++l.levels[ss->ply];
            ++l.charges[charge];
            l.second += pvIdx == 1;
            l.pv += PvNode;
            l.cut += cutNode;
            l.all += allNode;
            l.odd += ss->ply & 1;
            l.inherited += inherited;
            l.spent += nextCost;
            l.ranks += moveCount;
            l.depths += newDepth;
            assert(newDepth == 16 - ss->ply);
            ss->reduction = 0;
            if (!PvNode || moveCount > 1)
            {
                ++l.scouts;
                value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, newDepth, !cutNode, nextCost);
                l.raised += value > alpha;
            }
        }
        else if (relayPath)
        {
            newDepth = rootDepth - 1;
            ss->reduction = 0;
        }
        else if (contest)
        {
            // Plain PVS: no cheap reduced gate and no LMR extension. These
            // scouts are NonPV throughout, so their node spans do not overlap.
            auto& c = labCanopy;
            ++c.used;
            ++c.lanes[2 * (rootDepth - 15) + pvIdx];
            ++c.tested;
            c.odd += ss->ply & 1;
            c.roots += rootNode;
            c.prior += moveCount > 4;
            newDepth = depth - 1;
            c.layers += newDepth;
            ss->reduction = 0;
            value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, newDepth, true);
            c.nodes += u64(nodes) - nodeCount;
            c.raised += value > alpha;
        }
        else if (!verifyReply && depth >= 2 && moveCount > 1)
        {
            // In general we want to cap the LMR depth search at newDepth, but when
            // reduction is negative, we allow this move a limited search extension
            // beyond the first move depth. To avoid search explosion, extensions
            // are not allowed deep, relative to rootDepth, in the search tree.
            Depth d =
              std::max(1, newDepth + std::min(-r / 1024, ss->ply < 2 * rootDepth ? 2 : 0)) + PvNode;

            if (spareLatePly && d < newDepth)
            {
                ++d;
                ++labRestored;
            }
            // One ply of an actual reduction only, before the original null-window
            // search. No extra recheck, score change or deeper root iteration.
            if (threat && d < newDepth)
            {
                ++d;
                ++labThreat.restored;
                labThreat.forks += threat == 2;
            }
            if (openContact && d < newDepth)
            {
                ++d;
                ++labOpenContact.restored;
            }
            // Restore at most one reduced ply. No additional root search or score bonus.
            if (labFocus && PvNode && depth >= 5 && ss->ply <= 5 && d < newDepth && !capture)
            {
                if ((labFocus & 1) && ss->ply % 2 == 1 && (givesCheck || ss->inCheck))
                {
                    ++d;
                    ++labDefenses;
                }
                if ((labFocus & 4) && ss->ply % 2 == 0 && !ss->inCheck
                    && Lab::major_count(pos) <= 4 && (type_of(movedPiece) == PAWN || givesCheck))
                {
                    ++d;
                    ++labProgress;
                }
            }
            // Repeated reductions can spend most of a path's horizon on the
            // first few moves. Account for total depth already missing at
            // this node, not just the last edge. No extension beyond normal
            // depth, no root/PV move or window change, no extra search.
            bool adjusted = false;
            if constexpr (!PvNode)
            {
                if (labFrontier.active && rootDepth >= 12 && ss->ply >= 2 && !excludedMove
                    && !ss->inCheck && depth >= 4 && moveCount <= 6 && std::abs(alpha) <= 240
                    && newDepth - d >= 2)
                {
                    const int deficit = int(rootDepth) - ss->ply - depth;
                    if (deficit >= 3)
                    {
                        const int restore = std::min({2, deficit - 2, int(newDepth - d - 1)});
                        ++labFrontier.tested;
                        labFrontier.odd += ss->ply & 1;
                        labFrontier.before += newDepth - d;
                        labFrontier.units += restore;
                        d += restore;
                        labFrontier.after += newDepth - d;
                        adjusted = true;
                    }
                }
            }
            ss->reduction = newDepth - d;
            value         = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, d, true);
            ss->reduction = 0;
            if (adjusted && value > alpha)
                ++labFrontier.raised;

            if (nominate && value <= alpha && !is_decisive(value)
                && newDepth >= 3 && newDepth <= 11 && newDepth - d >= 2
                && (value > nominee.score
                    || (value == nominee.score && newDepth - d > nominee.full - nominee.scout)))
                nominee = {move, value, d, newDepth, moveCount, ss->statScore, bool(nominee.move)};

            bool nearRootFailLow = false;
            if (finalRootCall && d < newDepth)
            {
                ++labRootLmr.reduced;
                labRootLmr.maxReduction = std::max(labRootLmr.maxReduction, newDepth - d);
                labRootLmr.nodes += nodes - nodeCount;
                if (value <= alpha)
                {
                    ++labRootLmr.low;
                    nearRootFailLow = !is_decisive(alpha) && alpha - value <= LAB_ROOT_LMR_MARGIN;
                    labRootLmr.near += nearRootFailLow;
                }
            }

            // Do a full-depth search when reduced LMR search fails high
            // (*Scaler) Shallower searches here don't scale well
            if (value > alpha)
            {
                // Adjust full-depth search based on LMR results - if the result was
                // good enough search deeper, if it was bad enough search shallower.
                const bool doDeeperSearch    = d < newDepth && value > bestValue + 59;
                const bool doShallowerSearch = value < bestValue + 9;

                newDepth += doDeeperSearch - doShallowerSearch;

                if (newDepth > d)
                    value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, newDepth, !cutNode);

                // Post LMR continuation history updates
                update_continuation_histories(ss, movedPiece, move.to_sq(), 1525);
            }
            else if (nearRootFailLow && labRootRecheck.enabled && !is_decisive(value)
                     && pvIdx < labRootRecheck.counts.size() && !threads.stop)
            {
                // A close fail-low is only a bound from a reduced search. Allow a small
                // number of distinct candidates per PV across all aspiration retries.
                // Keep the normal null window and do not extend beyond newDepth here.
                auto& tried = labRootRecheck.tried;
                if (tried.size() < LAB_ROOT_RECHECK_LIMIT
                    && std::find(tried.begin(), tried.end(), move) == tried.end())
                {
                    tried.push_back(move);
                    ++labRootRecheck.counts[pvIdx];
                    const u64 before = nodes;
                    value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, newDepth, true);
                    labRootRecheck.nodes += nodes - before;
                    if (value > alpha && !threads.stop)
                    {
                        ++labRootRecheck.raised;
                        update_continuation_histories(ss, movedPiece, move.to_sq(), 1525);
                    }
                    // Step 20 will search a full PV at newDepth only if this cleared alpha.
                }
            }
        }

        // Step 19. Full-depth search when LMR is skipped
        else if (!verifyReply && (!PvNode || moveCount > 1))
        {
            // Increase reduction if ttMove is not present
            if (!ttData.move)
                r += 980;

            // If expected reduction is high, we reduce search depth here
            value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha,
                                   newDepth - (r > 3141) - (r > 4874 && newDepth > 2), !cutNode);
        }

        // Step 20. For PV nodes only, do a full PV search on the first move
        // or after a fail high, otherwise let the parent node fail low with
        // value <= alpha and try another move.
        if (PvNode && (moveCount == 1 || relayPath || verifyReply || value > alpha))
        {
            (ss + 1)->pv = &pv;
            (ss + 1)->pv->clear();

            // Extend move from transposition table if we are about to dive
            // into qsearch. Decisive score handling improves mate finding
            // and retrograde analysis.
            if (move == ttData.move
                && ((is_valid(ttData.value) && is_decisive(ttData.value) && ttData.depth > 0)
                    || ttData.depth > 1))
                newDepth = std::max(newDepth, 1);

            value = -search<PV>(pos, ss + 1, -beta, -alpha, newDepth, false, nextCost);
            if (verifyReply)
            {
                labReply.nodes += u64(nodes) - nodeCount;
                labReply.raised += value > alpha;
            }
        }

        // Step 21. Undo move
        undo_move(pos, move);
        if (scarce)
        {
            assert(labScarce.marked);
            labScarce.marked = false;
            labScarce.nodes += u64(nodes) - nodeCount;
        }

        assert(value > -VALUE_INFINITE && value < VALUE_INFINITE);

        // Step 22. Check for a new best move
        // If a stop occurred, the value of the search cannot be trusted,
        // and we return immediately without updating the best move,
        // principal variation or transposition table.
        if (threads.stop.load(std::memory_order_relaxed))
            return VALUE_ZERO;

        if (rootNode)
        {
            RootMove& rm = *std::find(rootMoves.begin(), rootMoves.end(), move);

            rm.effort += nodes - nodeCount;

            u64 N      = nodes - nodeCount;
            u64 E_prev = std::max(u64(1), rm.effort - N);

            // Exponential moving average parameters for root move
            constexpr u64 Scale          = 32;
            constexpr u64 ChiNumerator   = 3;
            constexpr u64 ChiDenominator = 2;   // Chi = 3/2 = 1.5
            constexpr u64 MinWeight      = 12;  // 37.5% minimum weight
            constexpr u64 MaxWeight      = 24;  // 75% maximum weight

            u64 w     = std::clamp((Scale * N * ChiDenominator)
                                     / (N * ChiDenominator + ChiNumerator * E_prev),
                                   MinWeight, MaxWeight);
            u64 w_mss = std::min(w, u64(16));
            i64 v2    = i64(value) * std::abs(value);

            if (rm.averageScore == -VALUE_INFINITE)
                rm.averageScore = value;
            else
                rm.averageScore = Value((value * w + rm.averageScore * (Scale - w)) / Scale);

            if (rm.meanSquaredScore == -VALUE_INFINITE * VALUE_INFINITE)
                rm.meanSquaredScore = value * std::abs(value);
            else
                rm.meanSquaredScore =
                  Value((v2 * w_mss + int64_t(rm.meanSquaredScore) * (Scale - w_mss)) / Scale);

            // PV move or new best move?
            if (moveCount == 1 || value > alpha)
            {
                rm.score = rm.uciScore = value;
                rm.selDepth            = selDepth;
                rm.unset_inexact();

                if (value >= beta)
                {
                    rm.inexactLower = true;
                    rm.uciScore     = beta;
                }
                else if (value <= alpha)
                {
                    rm.inexactUpper = true;
                    rm.uciScore     = alpha;
                }

                rm.pv.resize(1);

                assert((ss + 1)->pv);

                for (Move pvMove : *(ss + 1)->pv)
                    rm.pv.push_back(pvMove);

                // We record how often the best move has been changed in each iteration.
                // This information is used for time management. In MultiPV mode,
                // we must take care to only do this for the first PV line.
                if (moveCount > 1 && !pvIdx)
                    ++bestMoveChanges;
            }
            else
                // All other moves but the PV are set to the lowest value: this
                // is not a problem when sorting because the sort is stable and the
                // move position in the list is preserved -- just the PV is pushed up.
                rm.score = -VALUE_INFINITE;
        }

        // If we have an alternative move equal in value to the current bestmove,
        // we sometimes promote it to bestmove by pretending it just exceeds
        // alpha (but not beta).
        int inc = (value == bestValue && ss->ply + 2 >= rootDepth && (int(nodes) & 14) == 0
                   && !is_win(std::abs(value) + 1));

        if (value + inc > bestValue)
        {
            bestValue = value;

            if (value + inc > alpha)
            {
                bestMove = move;

                // Update PV even in fail-high case
                if (PvNode && !rootNode)
                    ss->pv->update(move, (ss + 1)->pv);

                if (value >= beta)
                {
                    // (*Scaler) Infrequent and small updates scale well
                    ss->cutoffCnt += (extension < 2) || PvNode;
                    assert(value >= beta);  // Fail high
                    break;
                }

                // Reduce other moves if we have found at least one score improvement
                if (depth > 3 && depth < 11 && !is_decisive(value))
                    depth -= 3;

                assert(depth > 0);
                alpha = value;  // Update alpha! Always alpha < beta
            }
        }

        // If the move is worse than some previously searched move,
        // remember it, to update its stats later.
        if (move != bestMove && moveCount <= SEARCHEDLIST_CAPACITY)
        {
            if (capture)
                capturesSearched.push_back(move);
            else
                quietsSearched.push_back(move);
        }
    }

    if constexpr (!PvNode)
        if (nominee.move && bestValue <= alpha && !bestMove && !threads.stop)
        {
            auto& e = labEncore;
            assert(nominate && beta == alpha + 1 && !e.inside);
            auto& used = e.lanes[2 * (rootDepth - 12) + pvIdx];
            // Descendants can exhaust this lane during the ordinary loop.
            // The re-search itself cannot spend any nested allowances.
            if (used < 128)
            {
                ++used;
                ++e.tested;
                e.odd += ss->ply & 1;
                e.captures += pos.capture(nominee.move);
                e.before += nominee.scout;
                e.after += nominee.full;
                e.restored += nominee.full - nominee.scout;
                e.replaced += nominee.replaced;
                const u64 before = nodes;
                const Stack saved = *ss;
                ss->moveCount = nominee.rank;
                ss->statScore = nominee.stat;
                ss->reduction = 0;
                (ss + 1)->priorNMPFailHigh = 0;
                e.inside = true;
                do_move(pos, nominee.move, st, ss);
                value = -search<NonPV>(pos, ss + 1, -beta, -alpha, nominee.full, !cutNode);
                undo_move(pos, nominee.move);
                e.inside = false;
                e.nodes += u64(nodes) - before;
                *ss = saved;
                if (threads.stop)
                    return VALUE_ZERO;

                bestValue = std::max(bestValue, value);
                if (value >= beta)
                {
                    ++e.raised;
                    ++ss->cutoffCnt;
                    bestMove = nominee.move;
                    // This move won the node. Don't penalize it as a loser.
                    auto& list = pos.capture(bestMove) ? capturesSearched : quietsSearched;
                    SearchedList kept{};
                    for (Move m : list)
                        if (m != bestMove)
                            kept.push_back(m);
                    list = kept;
                }
            }
        }

    // Step 23. Check for mate and stalemate, otherwise update bestmove/countermove stats

    assert(moveCount || !ss->inCheck || excludedMove || !MoveList<LEGAL>(pos).size());

    // Adjust best value for fail high cases
    if (bestValue >= beta && !is_decisive(bestValue) && !is_decisive(alpha))
        bestValue = (bestValue * depth + beta) / (depth + 1);

    // All legal moves have been searched: if there are no legal moves, it
    // must be a mate or a stalemate (just a fail low score if we are in a
    // singular extension search).
    if (!moveCount)
        bestValue = excludedMove ? alpha : mated_in(ss->ply);

    // If there is a move that produces search value greater than alpha,
    // we update the stats of searched moves.
    else if (bestMove)
    {
        update_all_stats(pos, ss, *this, bestMove, prevSq, quietsSearched, capturesSearched, depth,
                         ttData.move, PvNode);
        if (!PvNode)
            ttMoveHistory << (bestMove == ttData.move ? 799 : -863);
    }

    // Bonus for prior quiet countermove that caused the fail low
    else if (!priorCapture && prevSq != SQ_NONE)
    {
        int bonusScale = -231;
        bonusScale -= (ss - 1)->statScore / 73;
        bonusScale += std::min(62 * depth, 512);
        bonusScale += 152 * ((ss - 1)->moveCount > 13);
        bonusScale += 76 * (!ss->inCheck && bestValue <= ss->staticEval - 166);
        bonusScale += 163 * (!(ss - 1)->inCheck && bestValue <= -(ss - 1)->staticEval - 109);

        bonusScale = std::max(bonusScale, 0);

        // scaledBonus ranges from 0 to roughly 2.3M, overflows happen for
        // multipliers larger than 900
        const int scaledBonus = std::min(148 * depth - 86, 2188) * bonusScale;

        update_continuation_histories(ss - 1, pos.piece_on(prevSq), prevSq,
                                      scaledBonus * 192 / 16384);

        mainHistory[~us][((ss - 1)->currentMove).raw()] << scaledBonus * 216 / 32768;

        if (type_of(pos.piece_on(prevSq)) != PAWN)
            sharedHistory.pawn_entry(pos)[pos.piece_on(prevSq)][prevSq] << scaledBonus * 244 / 8192;
    }

    // Bonus for prior capture countermove that caused the fail low
    else if (prevSq != SQ_NONE)
    {
        assert(priorCapture);

        Piece capturedPiece = pos.captured_piece();
        assert(capturedPiece != NO_PIECE);
        captureHistory[pos.piece_on(prevSq)][prevSq][type_of(capturedPiece)] << 990;
    }

    if (PvNode)
        bestValue = std::min(bestValue, maxValue);

    // If no good move is found and the previous position was ttPv, then the previous
    // opponent move is probably good and the new position is added to the search tree.
    if (bestValue <= alpha)
        ss->ttPv = ss->ttPv || (ss - 1)->ttPv;

    // Step 24. Write gathered information in transposition table. Note that the
    // static evaluation is saved as it was before correction history.
    if (!excludedMove && !(rootNode && pvIdx))
        ttWriter.write(posKey, value_to_tt(bestValue, ss->ply), ss->ttPv,
                       bestValue >= beta    ? BOUND_LOWER
                       : PvNode && bestMove ? BOUND_EXACT
                                            : BOUND_UPPER,
                       moveCount != 0 ? depth : std::min(MAX_PLY - 1, depth + 6), bestMove,
                       unadjustedStaticEval, tt.generation());

    if (!rootNode && labLagged.bank && rootDepth >= 8 && rootDepth <= 16 && depth >= 4
        && moveCount && !excludedMove && !ss->inCheck && !is_decisive(bestValue)
        && !(bestMove && (pos.capture(bestMove) || pos.gives_check(bestMove))))
    {
        const Bound bound = bestValue >= beta ? BOUND_LOWER
                          : PvNode && bestMove ? BOUND_EXACT : BOUND_UPPER;
        labLagged.learn(pos, ss, to_corrected_static_eval(unadjustedStaticEval, correctionValue),
                        bestValue, bound);
    }

    // Adjust correction history if the best move is not a capture and
    // the error direction matches whether we are above/below bounds.
    if (!ss->inCheck && !(bestMove && pos.capture(bestMove))
        && (bestValue > ss->staticEval) == bool(bestMove))
    {
        auto bonus =
          std::clamp(int(bestValue - ss->staticEval) * depth * (bestMove ? 12 : 17) / 128,
                     -CORRECTION_HISTORY_LIMIT / 4, CORRECTION_HISTORY_LIMIT / 4);
        update_correction_history(pos, ss, *this, 1091 * bonus / 1024);
    }

    // The search is now complete
    assert(-VALUE_INFINITE < bestValue && bestValue < VALUE_INFINITE);
    return bestValue;
}


// Verify up to two legal continuations of a cut node. The scouts use
// ordinary child search and are charged to this search's node counter.
Value Search::Worker::legal_support(Position& pos, Stack* ss, Value beta, Depth depth, Move ttMove) {
    assert(!labWitness.inside && !ss->excludedMove && !ss->inCheck && ss->ply > 0);
    auto& w = labWitness;
    ++w.used;
    ++w.tested;
    w.odd += ss->ply & 1;
    w.inside = true;
    const u64 before = nodes;
    const Stack saved = *ss;
    const Depth child = std::min(5, depth / 2);
    const PieceToHistory* cont[] = {
      (ss - 1)->continuationHistory, (ss - 2)->continuationHistory, (ss - 3)->continuationHistory,
      (ss - 4)->continuationHistory, (ss - 5)->continuationHistory, (ss - 6)->continuationHistory};
    MovePicker picker(pos, ttMove, depth, &mainHistory, &lowPlyHistory, &captureHistory, cont,
                      &sharedHistory, ss->ply);
    Value v = -VALUE_INFINITE;
    int n = 0;
    while (n < 2 && !threads.stop)
    {
        const Move m = picker.next_move();
        if (!m)
            break;
        if (!pos.legal(m))
            continue;
        StateInfo st;
        ss->moveCount = ++n;
        ss->reduction = 0;
        (ss + 1)->priorNMPFailHigh = 0;
        do_move(pos, m, st, ss);
        v = -search<NonPV>(pos, ss + 1, -beta, 1 - beta, child, false);
        undo_move(pos, m);
        if (v >= beta)
            break;
    }
    *ss = saved;
    w.inside = false;
    w.nodes += u64(nodes) - before;
    w.moves += n;
    w.layers += child * n;
    if (v >= beta)
        (n == 1 ? w.first : w.second)++;
    else if (n)
        ++w.failed;
    else
        ++w.empty;
    return v;
}


// Quiescence search function, which is called by the main search function with
// depth zero, or recursively with further decreasing depth. With depth <= 0, we
// "should" be using static eval only, but tactical moves may confuse the static eval.
// To fight this horizon effect, we implement this qsearch of tactical moves.
// See https://www.chessprogramming.org/Horizon_Effect
// and https://www.chessprogramming.org/Quiescence_Search
template<NodeType nodeType>
Value Search::Worker::qsearch(Position& pos, Stack* ss, Value alpha, Value beta, bool horizon) {

    static_assert(nodeType != Root);
    constexpr bool PvNode = nodeType == PV;

    assert(alpha >= -VALUE_INFINITE && alpha < beta && beta <= VALUE_INFINITE);
    assert(PvNode || (alpha == beta - 1));

    PVMoves   pv;
    StateInfo st;

    Key   posKey;
    Move  move, bestMove;
    Value bestValue, value, futilityBase;
    bool  pvHit, givesCheck, capture;
    int   moveCount;

    // Step 1. Initialize node
    if (PvNode)
    {
        (ss + 1)->pv = &pv;
        ss->pv->clear();
    }

    bestMove    = Move::none();
    ss->inCheck = bool(pos.checkers());
    moveCount   = 0;
    const bool tryQuietChecks = horizon && !ss->inCheck;

    // Used to send selDepth info to GUI (selDepth counts from 1, ply from 0)
    if (PvNode && selDepth < ss->ply + 1)
        selDepth = ss->ply + 1;

    // Step 2. Check for repetition or maximum ply reached
    Value result = VALUE_NONE;
    if (pos.rule_judge(result, ss->ply))
        return result;
    if (result != VALUE_NONE)
    {
        assert(result != VALUE_DRAW);

        // 2 fold result is mate for us, the only chance for the opponent is to get a draw
        // We can guarantee to get at least a draw score during searching for that line
        if (result > VALUE_DRAW)
            alpha = std::max(alpha, VALUE_DRAW);
        // 2 fold result is mated for us, the only chance for us is to get a draw
        // We can guarantee to get no more than a draw score during searching for that line
        else
            beta = std::min(beta, VALUE_DRAW);

        if (alpha >= beta)
            return alpha;
    }

    if (ss->ply >= MAX_PLY)
        return !ss->inCheck ? evaluate(pos) : VALUE_DRAW;

    assert(0 <= ss->ply && ss->ply < MAX_PLY);

    // Step 3. Transposition table lookup
    // Capture-only and checking qsearch have different available moves. Keep
    // their bounds separate, including between this node and its descendants.
    posKey                         = pos.search_key() ^ (tryQuietChecks ? LAB_QCHECK_KEY : 0)
                                   ^ (labScarce.marked ? LAB_SCARCE_KEY : 0);
    auto [ttHit, ttData, ttWriter] = tt.probe(posKey);

    ss->ttHit    = ttHit;
    ttData.move  = ttHit ? ttData.move : Move::none();
    ttData.value = ttHit ? value_from_tt(ttData.value, ss->ply, pos.draw_clock_headroom()) : VALUE_NONE;
    pvHit        = ttHit && ttData.is_pv;

    // At non-PV nodes we check for an early TT cutoff
    if (!PvNode && ttData.depth >= DEPTH_QS && is_valid(ttData.value)
        && (ttData.bound & (ttData.value >= beta ? BOUND_LOWER : BOUND_UPPER)))
        return ttData.value;

    // Step 4. Static evaluation of the position
    Value unadjustedStaticEval = VALUE_NONE;
    if (ss->inCheck)
        bestValue = futilityBase = -VALUE_INFINITE;
    else
    {
        const auto correctionValue = correction_value(*this, pos, ss);
        auto calibrated = [&]() {
            Value base = to_corrected_static_eval(unadjustedStaticEval, correctionValue);
            return labLagged.bank ? labLagged.apply(pos, ss, base, rootDepth, true) : base;
        };

        if (ss->ttHit)
        {
            // Never assume anything about values stored in TT
            unadjustedStaticEval = ttData.eval;

            if (!is_valid(unadjustedStaticEval))
                unadjustedStaticEval = evaluate(pos);

            ss->staticEval = bestValue = calibrated();

            // ttValue can be used as a better position evaluation
            if (is_valid(ttData.value) && !is_decisive(ttData.value)
                && (ttData.bound & (ttData.value > bestValue ? BOUND_LOWER : BOUND_UPPER)))
                bestValue = ttData.value;
        }
        else
        {
            unadjustedStaticEval = evaluate(pos);
            ss->staticEval       = bestValue = calibrated();
        }

        // Stand pat. Return immediately if static value is at least beta
        if (bestValue >= beta)
        {
            assert(!is_decisive(bestValue));
            bestValue = (464 * bestValue + 560 * beta) / 1024;

            if (!ss->ttHit)
                ttWriter.write(posKey, VALUE_NONE, false, BOUND_LOWER, DEPTH_UNSEARCHED,
                               Move::none(), unadjustedStaticEval, tt.generation());
            return bestValue;
        }

        if (bestValue > alpha)
            alpha = bestValue;

        futilityBase = ss->staticEval + 219;
    }

    const PieceToHistory* contHist[] = {(ss - 1)->continuationHistory};

    Square prevSq = ((ss - 1)->currentMove).is_ok() ? ((ss - 1)->currentMove).to_sq() : SQ_NONE;

    // Only the first qsearch node reached from a regular horizon may add quiet
    // checks. Internal qsearch calls, ProbCut and razoring keep the old budget.
    MovePicker mp(pos, ttData.move, DEPTH_QS, &mainHistory, &lowPlyHistory, &captureHistory,
                  contHist, &sharedHistory, ss->ply, tryQuietChecks);

    // Step 5. Loop through all pseudo-legal moves until no moves remain
    // or a beta cutoff occurs.
    while ((move = mp.next_move()) != Move::none())
    {
        assert(move.is_ok());

        if (!pos.legal(move))
            continue;

        givesCheck = pos.gives_check(move);
        capture    = pos.capture(move);
        const bool quietCheck = tryQuietChecks && !capture && givesCheck;

        moveCount++;

        // Step 6. Pruning
        bool restored = false;
        if (!is_loss(bestValue))
        {
            // Futility pruning and moveCount pruning
            if (!givesCheck && move.to_sq() != prevSq && !is_loss(futilityBase))
            {
                if (moveCount > 2)
                    continue;

                Value futilityValue = futilityBase + PieceValue[pos.piece_on(move.to_sq())];

                // If static eval + value of piece we are going to capture is
                // much lower than alpha, we can prune this move.
                if (futilityValue <= alpha)
                {
                    bestValue = std::max(bestValue, futilityValue);
                    continue;
                }

                // If static exchange evaluation is low enough, we can prune
                if (!pos.see_ge(move, alpha - futilityBase))
                {
                    bestValue = std::max(bestValue, std::min(alpha, futilityBase));
                    continue;
                }
            }

            // A static exchange test does not account for having to answer a check.
            // Keep the original move stream and restore only otherwise skipped edges.
            if ((!capture && !quietCheck) || !pos.see_ge(move, -106))
            {
                if (!labSettlement.active || !(ss->inCheck || (capture && givesCheck)))
                    continue;
                restored = true;
            }
        }

        // Step 7. Make and search the move
        u64 before = 0;
        if (restored)
        {
            auto& r = labSettlement;
            ++r.tested;
            r.quiet += !capture;
            r.escape += capture && ss->inCheck;
            r.checking += !ss->inCheck;
            r.other += pos.side_to_move() != pos.lab_tension_side();
            r.pv += PvNode;
            if (!r.nesting++)
            {
                ++r.outer;
                before = nodes;
            }
        }
        labQuietChecks.searched += quietCheck;
        do_move(pos, move, st, givesCheck, capture, ss);

        value = -qsearch<nodeType>(pos, ss + 1, -beta, -alpha);
        undo_move(pos, move);
        if (restored)
        {
            auto& r = labSettlement;
            r.raised += value > alpha;
            r.cut += value >= beta;
            // Nested rescues are counted as edges but their work is already in the outer span.
            if (!--r.nesting)
                r.nodes += u64(nodes) - before;
        }

        assert(value > -VALUE_INFINITE && value < VALUE_INFINITE);

        // Step 8. Check for a new best move
        if (value > bestValue)
        {
            bestValue = value;

            if (value > alpha)
            {
                bestMove = move;

                // Update pv even in fail-high case
                if (PvNode)
                    ss->pv->update(move, (ss + 1)->pv);

                if (value < beta)  // Update alpha here!
                    alpha = value;
                else
                {
                    labQuietChecks.cutoffs += quietCheck;
                    break;  // Fail high
                }
            }
        }
    }

    // Step 9. Check for mate and stalemate
    // All legal moves have been searched. A special case: if no legal
    // moves were found, it is checkmate.
    if (!moveCount && (ss->inCheck || [&] {
            for (const auto& m : MoveList<QUIETS>(pos))
                if (pos.legal(m))
                    return false;
            return true;
        }()))
    {
        assert(!MoveList<LEGAL>(pos).size());
        return mated_in(ss->ply);  // Plies to mate from the root
    }

    if (!is_decisive(bestValue) && bestValue > beta)
        bestValue = (477 * bestValue + 547 * beta) / 1024;

    // Step 10. Save gathered info in transposition table. The static evaluation
    // is saved as it was before adjustment by correction history.
    ttWriter.write(posKey, value_to_tt(bestValue, ss->ply), pvHit,
                   bestValue >= beta ? BOUND_LOWER : BOUND_UPPER, DEPTH_QS, bestMove,
                   unadjustedStaticEval, tt.generation());

    // The search is now complete
    assert(-VALUE_INFINITE < bestValue && bestValue < VALUE_INFINITE);
    return bestValue;
}

int Search::Worker::reduction(bool i, Depth d, int mn) const {
    int reductionScale = reductions[d] * reductions[mn];
    return reductionScale + !i * reductionScale * 165 / 512 + 1931;
}

// elapsed() returns the time elapsed since the search started. If the
// 'nodestime' option is enabled, it will return the count of nodes searched
// instead. This function is called to check whether the search should be
// stopped based on predefined thresholds like time limits or nodes searched.
TimePoint Search::Worker::elapsed() const {
    return main_manager()->tm.elapsed([this]() { return threads.nodes_searched(); });
}


namespace {

// Count real attack lines, not just forward material. For the cannon,
// attacks_by uses the occupied board, so a screen is required. A single
// attacker cannot earn a coordination bonus by covering multiple squares.
int palace_coordination(const Position& pos, Color us) {
    const Bitboard palace = Palace & HalfBB[~us];
    const Bitboard exits  = Attacks::attacks_bb(KING, pos.king_square(~us));
    Bitboard       pieces = pos.pieces(us, ROOK, KNIGHT, CANNON, PAWN);
    Bitboard       covered = 0, doubled = 0;
    int            attackers = 0;
    while (pieces)
    {
        const Square    s = pop_lsb(pieces);
        const PieceType t = type_of(pos.piece_on(s));
        const Bitboard contact = palace & (t == PAWN ? Attacks::attacks_bb(t, s, us)
                                                      : Attacks::attacks_bb(t, s, pos.pieces()));
        attackers += bool(contact);
        doubled |= covered & contact;
        covered |= contact;
    }
    if (attackers < 2)
        return 0;
    return std::min(64, 8 * (attackers - 1) + 6 * popcount(covered & exits)
                          + 5 * popcount(doubled) + 3 * popcount(covered));
}

// Sparse endings: seek a supported pawn on a useful file. Do not reward
// drifting to the back rank or multiplying the same positional feature.
int escorted_pawn(const Position& pos, Color us) {
    Bitboard pawns = pos.pieces(us, PAWN) & HalfBB[~us];
    if (!pawns)
        return 0;
    const Bitboard cover = pos.attacks_by<ROOK>(us) | pos.attacks_by<KNIGHT>(us)
                         | pos.attacks_by<CANNON>(us) | pos.attacks_by<PAWN>(us);
    pawns &= cover;
    int best = 0;
    while (pawns)
    {
        const Square s = pop_lsb(pawns);
        const int advance = us == WHITE ? int(rank_of(s)) : 9 - int(rank_of(s));
        if (advance < 9)
        {
            const int gap = distance<File>(s, pos.king_square(~us));
            best = std::max(best, 8 * (advance - 4) + 6 * std::max(0, 3 - gap));
        }
    }
    return best;
}

}  // namespace

// Evaluate the current position of the game tree, from the point of view of
// the side to move.
Value Search::Worker::evaluate(const Position& pos) {
    const bool sample = labRegret.active && pos.side_to_move() != pos.lab_tension_side()
                     && Eval::NNUE::PSQFeatureSet::make_layer_stack_bucket(pos) == 23;
    Eval::NNUE::ValueSample features;
    Value unscaled = 0;
    const Value value = Eval::evaluate(network[numaAccessToken], pos, accumulatorStack, refreshTable,
                                       optimism[pos.side_to_move()], sample ? &features : nullptr,
                                       labFates.active ? &unscaled : nullptr);
    if (!pos.uses_lab_tension())
        return value;

    // A small root-side preference for keeping attacking options on both sides.
    // Fade out for clearly better/worse positions, or if either side has at most
    // a rook's worth of attacking material. Terminal values never use this term.
    constexpr Value Fade = 240, MaxBonus = 96, FullMaterial = LAB_TENSION_FULL;
    const Color root = pos.lab_tension_side();
    const int sign = pos.side_to_move() == root ? 1 : -1;
    const Value balance = Fade - std::abs(value);
    Value extra = labReturn.active ? labReturn.offset(pos, root, value) : 0;
    // An estimated opportunity for the root side, paid only by the responder.
    // The final sign below converts this to the side-to-move perspective.
    if (sample)
        extra += labRegret.cost(features, value);
    // Only static evaluations. No root score edits, extra go commands,
    // reductions, extensions, or changes to terminal/repetition handling.
    if ((labFocus & 8) && balance > 0 && Lab::major_count(pos) > 4)
    {
        const int ours = palace_coordination(pos, root);
        const int theirs = palace_coordination(pos, ~root);
        extra += (ours - theirs) * balance / Fade;
        labRing += extra != 0;
    }
    else if ((labFocus & 16) && Lab::major_count(pos) <= 4)
    {
        const int edge = sign * value;
        if (edge > 0 && edge < 600)
        {
            const int weight = std::min({edge, 120, 600 - edge});
            extra += escorted_pawn(pos, root) * weight / 120;
            labEscort += extra != 0;
        }
    }
    // At a late, sparse root with a long capture-free run, prefer retaining
    // that run in otherwise balanced lines. Only captures remove material in
    // Xiangqi, so this detects a reset by either player in this variation.
    // No history walk, path-dependent TT keys, or changes to terminal scores.
    if (labReserve.pieces && std::abs(value) < 120 && popcount(pos.pieces()) < labReserve.pieces)
    {
        const int cost = (120 - std::abs(value) + 4) / 5;
        extra -= cost;
        ++labReserve.hits;
        labReserve.units += cost;
    }
    // Only static leaf values, and never when a null move has invalidated
    // the clock. Reaching a mate or repetition still uses the exact rule score.
    auto finish = [&](Value v) {
        if (labFates.active)
            return labFates.apply(pos, unscaled, sign, Lab::major_count(pos), v);
        if (labScarce.marked)
        {
            auto& r = labScarce;
            ++r.seen;
            const int bonus = std::abs(v) > 4096 ? 0 : std::clamp((384 - sign * v) / 8, 0, 96);
            if (!bonus)
                return v;
            auto& s = r.first[sign < 0];
            const Value adjusted = v + sign * bonus;
            if (!s.before)
                s = {8192 + v, 8192 + adjusted};
            ++r.changed;
            r.units += bonus;
            r.other += sign < 0;
            r.behind += sign * v < 0;
            return adjusted;
        }
        if (labCapital.active)
        {
            const int margin = pos.lab_runway();
            if (margin == -9)
                return v;  // No valid clock after a null move
            auto& r = labCapital;
            ++r.seen;
            const int scale = std::clamp(576 - std::abs(value), 0, 384);
            if (!scale)
                return v;
            const int p = pos.count<PAWN>(root);
            const int stock = std::min(p, 2) * std::min(pos.count<ROOK>(), 2)
                            * std::max(0, Lab::major_count(pos) - 4);
            const int raw = margin < 0 ? -192 : 3 * stock * margin / 64;
            // Replace the original bonus, do not pay twice for retaining material.
            const Value adjusted = value + sign * (raw * scale / 384);
            if (adjusted == v)
                return v;
            const int change = sign * (adjusted - v);
            const int i = margin < 0 ? 2 : raw == 0 ? 1 : 0;
            auto& count = i == 2 ? r.late : i == 1 ? r.empty : r.kept;
            if (!count++)
                r.first[i] = {pos.game_ply(), pos.lab_natural_count(WHITE),
                              pos.lab_natural_count(BLACK), int(sign < 0), p,
                              pos.major_material(WHITE), pos.major_material(BLACK),
                              value + 1024, v + 1024, adjusted + 1024};
            ++r.tested;
            r.gain += std::max(0, change);
            r.cost += std::max(0, -change);
            return adjusted;
        }
        if (labRunway.active)
        {
            const int margin = pos.lab_runway();
            if (margin == -9)
                return v;
            auto& r = labRunway;
            ++r.seen;
            const int scale = std::clamp(480 - std::abs(v), 0, 320);
            if (!margin || !scale)
                return v;
            const bool late = margin < 0;
            const int ours = late ? 0 : invasion_space(pos, root);
            const int theirs = late ? 0 : invasion_space(pos, ~root);
            const int raw = late ? 24 * margin : (4 * ours - 2 * theirs) * margin / 64;
            const int amount = raw * scale / 320;
            if (!amount)
                return v;
            const int adjusted = v + sign * amount;
            if (late ? !r.late : r.tested == r.late)
                r.first[late] = {pos.game_ply(), pos.lab_natural_count(WHITE),
                                 pos.lab_natural_count(BLACK), int(sign < 0),
                                 ours, theirs, v + 1024, adjusted + 1024};
            ++r.tested;
            r.late += late;
            r.gain += std::max(0, amount);
            r.charge += std::max(0, -amount);
            return adjusted;
        }
        if (!pos.lab_shortfall())
            return v;
        auto& d = labDeadline;
        ++d.seen;
        const int cost = std::min(192, std::max(0, 576 - std::abs(v)) / 2);
        if (!cost)
            return v;
        const int adjusted = v - sign * cost;
        if (!d.tested)
        {
            d.ply = pos.game_ply();
            d.red = pos.lab_natural_count(WHITE);
            d.black = pos.lab_natural_count(BLACK);
            d.turn = sign < 0;
            d.before = v + 1024;
            d.after = adjusted + 1024;
        }
        ++d.tested;
        d.units += cost;
        d.capped += cost == 192;
        d.opposite += sign < 0;
        return adjusted;
    };
    if (balance <= 0)
        return finish(value + sign * extra);

    // Reward the first unilateral breach of an initially intact palace.
    // Keep our own shell and enough major pieces to exploit the opening.
    // Neither repeated guard captures nor a mutual exchange earn extra units.
    if (labBreach.active && pos.count<ADVISOR>(~root) + pos.count<BISHOP>(~root) < 4
        && pos.count<ADVISOR>(root) + pos.count<BISHOP>(root) == 4 && Lab::major_count(pos) > 4
        && popcount(pos.pieces(root, ROOK, KNIGHT, CANNON)) >= 3)
    {
        const Value reward = 32 * balance / Fade;
        extra += reward;
        labBreach.hits += reward != 0;
        labBreach.units += reward;
    }

    const Value material = std::clamp(std::min(pos.major_material(WHITE), pos.major_material(BLACK))
                                       - RookValue, 0, FullMaterial);
    const Value bonus = MaxBonus * material * balance / (FullMaterial * Fade);
    // At a rich root the ordinary tension bonus can stay saturated through a
    // mutual liquidation. Cap only its material factor, and only after each
    // side lost at least one major of the SAME type. Neither an isolated
    // capture nor an exchange of unlike pieces is sufficient. Multiple pairs
    // do not stack, and the normal taper takes over below the new cap.
    constexpr Value TradeCap = 2 * KnightValue;
    if (labTrade.active && material > TradeCap
        && pos.major_material(WHITE) < labTrade.material[WHITE]
        && pos.major_material(BLACK) < labTrade.material[BLACK]
        && ((pos.count<ROOK>(WHITE) < labTrade.rooks[WHITE]
             && pos.count<ROOK>(BLACK) < labTrade.rooks[BLACK])
            || (pos.count<KNIGHT>(WHITE) < labTrade.knights[WHITE]
                && pos.count<KNIGHT>(BLACK) < labTrade.knights[BLACK])
            || (pos.count<CANNON>(WHITE) < labTrade.cannons[WHITE]
                && pos.count<CANNON>(BLACK) < labTrade.cannons[BLACK])))
    {
        const Value cost = bonus - MaxBonus * TradeCap * balance / (FullMaterial * Fade);
        extra -= cost;
        labTrade.hits += cost != 0;
        labTrade.saturated += cost != 0 && material == FullMaterial;
        labTrade.units += cost;
    }
    return finish(value + sign * (bonus + extra));
}

namespace {

// Adjusts a mate score from "plies to mate from the root" to
// "plies to mate from the current position". Standard scores are unchanged.
// The function is called before storing a value in the transposition table.
Value value_to_tt(Value v, int ply) { return is_win(v) ? v + ply : is_loss(v) ? v - ply : v; }


// Inverse of value_to_tt(): it adjusts a mate score from the transposition
// table (which refers to the plies to mate/be mated from current position) to
// "plies to mate/be mated from the root". However, to avoid potentially false
// mate scores related to the 60 moves rule and the graph history interaction,
// we return the highest non-mate score instead.
Value value_from_tt(Value v, int ply, int drawHeadroom) {

    if (!is_valid(v))
        return VALUE_NONE;

    // Handle win
    if (is_win(v))
        // Downgrade a potentially false mate score
        return VALUE_MATE - v > drawHeadroom ? VALUE_MATE_IN_MAX_PLY - 1 : v - ply;

    // Handle loss
    if (is_loss(v))
        // Downgrade a potentially false mate score
        return VALUE_MATE + v > drawHeadroom ? VALUE_MATED_IN_MAX_PLY + 1 : v + ply;

    return v;
}


// Updates stats at the end of search() when a bestMove is found
void update_all_stats(const Position& pos,
                      Stack*          ss,
                      Search::Worker& workerThread,
                      Move            bestMove,
                      Square          prevSq,
                      SearchedList&   quietsSearched,
                      SearchedList&   capturesSearched,
                      Depth           depth,
                      Move            ttMove,
                      bool            PvNode) {

    CapturePieceToHistory& captureHistory = workerThread.captureHistory;
    Piece                  movedPiece     = pos.moved_piece(bestMove);
    PieceType              capturedPiece;

    int bonus =
      std::min(161 * depth - 87, 1608) + 331 * (bestMove == ttMove) + (ss - 1)->statScore / 32;
    int malus = std::min(859 * depth - 149, 2041);

    if (!PvNode)
        // Important: don't remove the cast to a 64-bit number else the multiplication
        // can overflow on 32-bit platforms which would change the bench signature
        bonus += int(bonus * u64(quietsSearched.size() + capturesSearched.size()) / 256);

    if (!pos.capture(bestMove))
    {
        update_quiet_histories(pos, ss, workerThread, bestMove, bonus * 893 / 1024);

        // Decrease stats for all non-best quiet moves
        int actualMalus = malus * 1108 / 1024;
        for (Move move : quietsSearched)
        {
            actualMalus = actualMalus * 955 / 1024;
            update_quiet_histories(pos, ss, workerThread, move, -actualMalus);
        }
    }
    else
    {
        // Increase stats for the best move in case it was a capture move
        capturedPiece = type_of(pos.piece_on(bestMove.to_sq()));
        captureHistory[movedPiece][bestMove.to_sq()][capturedPiece] << bonus * 1469 / 1024;
    }

    // Extra penalty for a quiet early move that was not a TT move in
    // previous ply when it gets refuted.
    if (prevSq != SQ_NONE && ((ss - 1)->moveCount == 1 + (ss - 1)->ttHit) && !pos.captured_piece())
        update_continuation_histories(ss - 1, pos.piece_on(prevSq), prevSq, -malus * 620 / 1024);

    // Decrease stats for all non-best capture moves
    for (Move move : capturesSearched)
    {
        movedPiece    = pos.moved_piece(move);
        capturedPiece = type_of(pos.piece_on(move.to_sq()));
        captureHistory[movedPiece][move.to_sq()][capturedPiece] << -malus * 1467 / 1024;
    }
}


// Updates the continuation histories for the move pairs formed by
// the current move and the moves played in previous plies.
void update_continuation_histories(Stack* ss, Piece pc, Square to, int bonus) {
    static constexpr std::array<ConthistBonus, 5> conthist_bonuses = {
      {{1, 538}, {2, 319}, {3, 146}, {4, 260}, {6, 221}}};

    // Multipliers for positive history consistency
    constexpr int CMHCMultipliers[] = {98, 100, 101, 100, 116, 119};
    int           positiveCount     = 0;

    for (const auto [i, weight] : conthist_bonuses)
    {
        // Only update the first 2 continuation histories if we are in check
        if (ss->inCheck && i > 2)
            break;

        if (((ss - i)->currentMove).is_ok())
        {
            auto& historyEntry = (*(ss - i)->continuationHistory)[pc][to];
            if (historyEntry > 0)
                positiveCount++;

            int multiplier = CMHCMultipliers[positiveCount];
            historyEntry << bonus * weight * multiplier / 65536 + 83 * (i < 2);
        }
    }
}

// Updates move sorting heuristics

void update_quiet_histories(
  const Position& pos, Stack* ss, Search::Worker& workerThread, Move move, int bonus) {

    Color us = pos.side_to_move();
    workerThread.mainHistory[us][move.raw()] << bonus;  // Untuned to prevent duplicate effort

    if (ss->ply < LOW_PLY_HISTORY_SIZE)
        workerThread.lowPlyHistory[ss->ply][move.raw()] << bonus * 700 / 1024;

    update_continuation_histories(ss, pos.moved_piece(move), move.to_sq(), bonus * 964 / 1024);

    workerThread.sharedHistory.pawn_entry(pos)[pos.moved_piece(move)][move.to_sq()]
      << bonus * (bonus > -7 ? 913 : 561) / 1024;
}
}

// Function to detect when we are out of available time and stop the search,
// and to print debug info.
void SearchManager::check_time(Search::Worker& worker) {

    if (--callsCnt > 0)
        return;

    // When using nodes, ensure checking rate is not lower than 0.1% of nodes
    callsCnt = worker.limits.nodes ? std::min(512, int(worker.limits.nodes / 1024)) : 512;

    static TimePoint lastInfoTime = now();

    TimePoint elapsed = tm.elapsed([&worker]() { return worker.threads.nodes_searched(); });
    TimePoint tick    = worker.limits.startTime + elapsed;

    if (tick - lastInfoTime >= 1000)
    {
        lastInfoTime = tick;
        dbg_print();
    }

    // We should not stop pondering until told so by the GUI
    if (ponder)
        return;

    if ((worker.limits.use_time_management() && (elapsed > tm.maximum() || stopOnPonderhit))
        || (worker.limits.movetime && elapsed >= worker.limits.movetime)
        || (worker.limits.nodes && worker.threads.nodes_searched() >= worker.limits.nodes))
        worker.threads.stop = true;
}

void SearchManager::output_pv(Search::Worker&           worker,
                              const ThreadPool&         threads,
                              const TranspositionTable& tt,
                              Depth                     depth) {

    const auto nodes     = threads.nodes_searched();
    auto&      rootMoves = worker.rootMoves;
    auto&      pos       = worker.rootPos;
    usize      multiPV   = std::min(usize(worker.options["MultiPV"]), rootMoves.size());

    for (usize i = 0; i < multiPV; ++i)
    {
        bool usePreviousScore = rootMoves[i].score == -VALUE_INFINITE;

        if (depth == 1 && usePreviousScore && i > 0)
            continue;

        Depth d = usePreviousScore ? std::max(1, depth - 1) : depth;
        Value v = usePreviousScore ? rootMoves[i].previousScore : rootMoves[i].uciScore;

        if (v == -VALUE_INFINITE)
            v = VALUE_ZERO;

        std::string pv;
        for (Move m : usePreviousScore ? rootMoves[i].previousPV : rootMoves[i].pv)
            pv += UCIEngine::move(m) + " ";

        // Remove last whitespace
        if (!pv.empty())
            pv.pop_back();

        auto wdl = worker.options["UCI_ShowWDL"] ? UCIEngine::wdl(v, pos) : "";

        // Scores cannot be both exact and inexact
        assert(!(rootMoves[i].inexactLower && rootMoves[i].inexactUpper));
        auto bound = rootMoves[i].inexactLower ? "lowerbound"
                   : rootMoves[i].inexactUpper ? "upperbound"
                                               : "";

        InfoFull info;

        info.depth    = d;
        info.selDepth = rootMoves[i].selDepth;
        info.multiPV  = i + 1;
        info.score    = {v, pos};
        info.wdl      = wdl;

        // Previous scores are exact, even though their flags may say otherwise
        if (!usePreviousScore)
            info.bound = bound;

        TimePoint time = std::max(TimePoint(1), tm.elapsed_time());
        info.timeMs    = time;
        info.nodes     = nodes;
        info.nps       = nodes * 1000 / time;
        info.tbHits    = 0;
        info.pv        = pv;
        info.hashfull  = tt.hashfull();

        updates.onUpdateFull(info);
    }
}

// Called in case we have no ponder move before exiting the search,
// for instance, in case we stop the search during a fail high at root.
// We try hard to have a ponder move to return to the GUI, otherwise
// in case of 'ponder on' we have nothing to think about.
bool RootMove::extract_ponder_from_tt(const TranspositionTable& tt, Position& pos) {

    assert(pv.size() == 1 && pv[0] != Move::none());

    StateInfo st;
    pos.do_move(pv[0], st, &tt);

    Value _;
    if (!pos.rule_judge(_, 1))
    {
        auto [ttHit, ttData, ttWriter] = tt.probe(pos.search_key());
        if (ttHit && MoveList<LEGAL>(pos).contains(ttData.move))
            pv.push_back(ttData.move);
    }

    pos.undo_move(pv[0]);
    return pv.size() > 1;
}


}  // namespace Stockfish
