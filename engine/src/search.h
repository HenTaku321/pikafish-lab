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

#ifndef SEARCH_H_INCLUDED
#define SEARCH_H_INCLUDED

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <cstring>

#include "history.h"
#include "lab_fates.h"
#include "lab_return.h"
#include "lab_regret.h"
#include "misc.h"
#include "nnue/nnue_accumulator.h"
#include "numa.h"
#include "position.h"
#include "score.h"
#include "timeman.h"
#include "types.h"

namespace Stockfish {

// Different node types, used as a template parameter
enum NodeType {
    NonPV,
    PV,
    Root
};

class TranspositionTable;
class ThreadPool;
class OptionsMap;

namespace Eval::NNUE {
class Network;
}

namespace Search {

// syzygy_extend_pv() may lead to PVs longer than MAX_PLY
struct RootPVMoves: public std::vector<Move> {
    RootPVMoves() { reserve(MAX_PLY); }
};

struct PVMoves {
    Move  moves[MAX_PLY + 1];
    usize length = 0;

    Move*       begin() { return moves; }
    const Move* begin() const { return moves; }
    Move*       end() { return moves + length; }
    const Move* end() const { return moves + length; }

    Move&       operator[](usize index) { return moves[index]; }
    const Move& operator[](usize index) const { return moves[index]; }

    bool  empty() const { return length == 0; }
    usize size() const { return length; }

    void clear() { length = 0; }

    void push_back(Move move) {
        assert(length < MAX_PLY + 1);
        moves[length++] = move;
    }

    void resize(usize newSize) {
        assert(newSize <= length);
        length = newSize;
    }

    void update(Move move, const PVMoves* childPv) {
        assert(childPv == nullptr || childPv->size() <= MAX_PLY);
        length = childPv ? childPv->length : 0;

        if (childPv)
            std::memcpy(moves + 1, childPv->moves, length * sizeof(Move));

        moves[0] = move;
        ++length;
    }

    PVMoves& operator=(const RootPVMoves& rhs) {
        length = std::min(rhs.size(), usize(MAX_PLY));
        std::memcpy(moves, rhs.data(), length * sizeof(Move));
        return *this;
    }
};

// Stack struct keeps track of the information we need to remember from nodes
// shallower and deeper in the tree during the search. Each search thread has
// its own array of Stack objects, indexed by the current ply.
struct Stack {
    PVMoves*                    pv;
    PieceToHistory*             continuationHistory;
    CorrectionHistory<PieceTo>* continuationCorrectionHistory;
    int                         ply;
    Move                        currentMove;
    Move                        excludedMove;
    Value                       staticEval;
    int                         statScore;
    int                         moveCount;
    bool                        inCheck;
    bool                        ttPv;
    bool                        ttHit;
    bool                        followPV;
    int                         cutoffCnt;
    int                         reduction;
    int                         priorNMPFailHigh;
};


// RootMove struct is used for moves at the root of the tree. For each root move
// we store a score and a PV (really a refutation in the case of moves which
// fail low). Score is normally set at -VALUE_INFINITE for all non-pv moves.
struct RootMove {

    explicit RootMove(Move m) { pv.push_back(m); }
    bool extract_ponder_from_tt(const TranspositionTable& tt, Position& pos);
    bool is_inexact() const { return inexactLower || inexactUpper; }
    bool is_exact_loss() const {
        return score != -VALUE_INFINITE && is_loss(score) && !is_inexact();
    }
    void unset_inexact() { inexactLower = inexactUpper = false; }
    bool operator==(const Move& m) const { return pv[0] == m; }
    // Sort in descending order
    bool operator<(const RootMove& m) const {
        return m.score != score ? m.score < score : m.previousScore < previousScore;
    }

    u64         effort           = 0;
    Value       score            = -VALUE_INFINITE;
    Value       previousScore    = -VALUE_INFINITE;
    Value       averageScore     = -VALUE_INFINITE;
    Value       meanSquaredScore = -VALUE_INFINITE * VALUE_INFINITE;
    Value       uciScore         = -VALUE_INFINITE;
    bool        inexactLower     = false;  // By default root scores are exact, unless flagged as a
    bool        inexactUpper     = false;  // one-sided bound here. See also `enum Bound` in types.h
    bool        previousScoreExact = false;
    int         selDepth           = 0;
    RootPVMoves pv, previousPV;
};

using RootMoves = std::vector<RootMove>;


// LimitsType struct stores information sent by the caller about the analysis required.
struct LimitsType {

    // Init explicitly due to broken value-initialization of non POD in MSVC
    LimitsType() {
        time[WHITE] = time[BLACK] = inc[WHITE] = inc[BLACK] = npmsec = movetime = TimePoint(0);
        movestogo = depth = mate = perft = infinite = 0;
        nodes                                       = 0;
        ponderMode                                  = false;
    }

    bool use_time_management() const { return time[WHITE] || time[BLACK]; }

    std::vector<std::string> searchmoves;
    TimePoint                time[COLOR_NB], inc[COLOR_NB], npmsec, movetime, startTime;
    int                      movestogo, depth, mate, perft, infinite;
    u64                      nodes;
    bool                     ponderMode;
};


// The UCI stores the uci options, thread pool, and transposition table.
// This struct is used to easily forward data to the Search::Worker class.
struct SharedState {
    SharedState(const OptionsMap&                                        optionsMap,
                ThreadPool&                                              threadPool,
                TranspositionTable&                                      transpositionTable,
                std::map<NumaIndex, SharedHistories>&                    sharedHists,
                const LazyNumaReplicatedSystemWide<Eval::NNUE::Network>& net) :
        options(optionsMap),
        threads(threadPool),
        tt(transpositionTable),
        sharedHistories(sharedHists),
        network(net) {}

    const OptionsMap&                                        options;
    ThreadPool&                                              threads;
    TranspositionTable&                                      tt;
    std::map<NumaIndex, SharedHistories>&                    sharedHistories;
    const LazyNumaReplicatedSystemWide<Eval::NNUE::Network>& network;
};

class Worker;

struct InfoShort {
    int   depth;
    Score score;
};

struct InfoFull: InfoShort {
    int              selDepth;
    usize            multiPV;
    std::string_view wdl;
    std::string_view bound;
    usize            timeMs;
    usize            nodes;
    usize            nps;
    usize            tbHits;
    std::string_view pv;
    int              hashfull;
};

struct InfoIteration {
    int              depth;
    std::string_view currmove;
    usize            currmovenumber;
};

// SearchManager manages the search from the main thread. It is responsible for
// keeping track of the time, and storing data strictly related to the main thread.
class SearchManager {
   public:
    using UpdateShort    = std::function<void(const InfoShort&)>;
    using UpdateFull     = std::function<void(const InfoFull&)>;
    using UpdateIter     = std::function<void(const InfoIteration&)>;
    using UpdateBestmove = std::function<void(std::string_view, std::string_view)>;
    using UpdateStart    = std::function<void()>;

    struct UpdateContext {
        UpdateShort    onUpdateNoMoves;
        UpdateFull     onUpdateFull;
        UpdateIter     onIter;
        UpdateBestmove onBestmove;
        UpdateStart    onStart;
    };


    SearchManager(const UpdateContext& updateContext) :
        updates(updateContext) {}

    void check_time(Search::Worker& worker);

    void output_pv(Search::Worker&           worker,
                   const ThreadPool&         threads,
                   const TranspositionTable& tt,
                   Depth                     depth);

    Stockfish::TimeManagement tm;
    double                    originalTimeAdjust;
    int                       callsCnt;
    std::atomic_bool          ponder;

    std::array<Value, 4> iterValue;
    double               previousTimeReduction;
    Value                bestPreviousScore;
    Value                bestPreviousAverageScore;
    bool                 stopOnPonderhit;

    const UpdateContext& updates;
};

// Search::Worker is the class that does the actual search.
// It is instantiated once per thread, and it is responsible for keeping track
// of the search history, and storing data required for the search.
class Worker {
   public:
    Worker(
      SharedState&, std::unique_ptr<SearchManager>, usize, usize, usize, NumaReplicatedAccessToken);

    // Reset histories, usually before a new game.
    void clear();

    // Called when the program receives the UCI 'go' command.
    // It searches from the root position and outputs the "bestmove".
    void start_searching();

    bool is_mainthread() const { return threadIdx == 0; }

    void ensure_network_replicated();

    // Public because they need to be updatable by the stats
    ButterflyHistory mainHistory;
    LowPlyHistory    lowPlyHistory;

    CapturePieceToHistory           captureHistory;
    CorrectionHistory<Continuation> continuationCorrectionHistory;

    TTMoveHistory    ttMoveHistory;
    SharedHistories& sharedHistory;
    ContinuationHistory (&continuationHistory)[2][2];

   private:
    bool iterative_deepening(bool neutral = false, Depth neutralDepth = 14);
    void solve_relay(bool verifyPair = false);
    void predict_replies();
    Key plan_key(const Position&, int ply) const;

    void do_move(Position& pos, const Move move, StateInfo& st, Stack* const ss);
    void do_move(Position&    pos,
                 const Move   move,
                 StateInfo&   st,
                 const bool   givesCheck,
                 const bool   capture,
                 Stack* const ss);
    void do_null_move(Position& pos, StateInfo& st, Stack* const ss);
    void undo_move(Position& pos, const Move move);
    void undo_null_move(Position& pos);
    Value legal_support(Position& pos, Stack* ss, Value beta, Depth depth, Move ttMove);

    // This is the main search function, for both PV and non-PV nodes
    template<NodeType nodeType>
    Value
    search(Position& pos, Stack* ss, Value alpha, Value beta, Depth depth, const bool cutNode,
           int pathCost = 4);

    // Quiescence search function, which is called by the main search
    template<NodeType nodeType>
    Value qsearch(Position& pos, Stack* ss, Value alpha, Value beta, bool horizon = false);

    int reduction(bool i, Depth d, int mn) const;

    // Pointer to the search manager, only allowed to be called by the main thread
    SearchManager* main_manager() const {
        assert(threadIdx == 0);
        assert(manager.get() != nullptr);
        return manager.get();
    }

    TimePoint elapsed() const;

    Value evaluate(const Position&);

    LimitsType limits;

    usize              pvIdx, pvLast;
    RelaxedAtomic<u64> nodes, bestMoveChanges;
    int                selDepth, nmpMinPly;

    Value optimism[COLOR_NB];
    Lab::ReturnHead labReturn;
    Lab::RegretHead labRegret;
    struct {
        struct Path {
            Move move = Move::none(), reply = Move::none();
            PVMoves tail{};
            Value value = VALUE_NONE;
            int localCp = 0, rootCp = 0, selective = 0, replyCp = 0;
            u64 forecast = 0, valuation = 0;
        };
        std::array<Path, 6> paths{};
        bool active = false, inside = false, ready = false;
        u64 tested = 0, solved = 0, nodes = 0, hits = 0, first = 0, second = 0;
    } labRelay{};
    struct {
        bool active = false;
        int used = 0;
        u64 tested = 0, raised = 0, nodes = 0, roots = 0, prior = 0, odd = 0, layers = 0;
        std::array<u64, 6> lanes{};
    } labCanopy{};
    struct {
        bool active = false;
        u64 seen = 0, tested = 0, units = 0, capped = 0, opposite = 0;
        int ply = 0, red = 0, black = 0, turn = 0, before = 0, after = 0;
    } labDeadline{};
    struct {
        bool active = false;
        int pawns = 0, rooks = 0, majors = 0;
        u64 seen = 0, tested = 0, kept = 0, empty = 0, late = 0, gain = 0, cost = 0;
        struct Sample {
            int ply = 0, red = 0, black = 0, turn = 0, p = 0, w = 0, b = 0;
            int initial = 0, before = 0, after = 0;
        };
        std::array<Sample, 3> first{};
    } labCapital{};
    struct {
        bool active = false;
        int nesting = 0;
        u64 tested = 0, quiet = 0, escape = 0, checking = 0, other = 0, pv = 0;
        u64 raised = 0, cut = 0, outer = 0, nodes = 0;
    } labSettlement{};
    struct {
        bool active = false, marked = false;
        int start = 0;
        u64 tested = 0, pv = 0, front = 0, plies = 0, depths = 0, nodes = 0;
        u64 seen = 0, changed = 0, units = 0, behind = 0, other = 0;
        struct Sample {
            int before = 0, after = 0;
        };
        std::array<Sample, 2> first{};
    } labScarce{};
    struct {
        bool active = false, inside = false;
        u64 tested = 0, raised = 0, odd = 0, captures = 0, nodes = 0;
        u64 before = 0, after = 0, restored = 0, replaced = 0;
        std::array<u64, 12> lanes{};
    } labEncore{};
    struct Lagged {
        struct Fit {
            Key key = 0;
            int n = 0, up = 0, sum = 0, change = 0;
        };
        struct Bucket {
            Fit read{}, write{};
            std::array<Key, 16> positions{};
        };
        using Bank = std::array<Bucket, 2048>;
        std::unique_ptr<Bank> bank;
        u64 lower = 0, upper = 0, exact = 0, published = 0, tested = 0;
        u64 positive = 0, rise = 0, fall = 0, qhits = 0, odd = 0, before = 0, after = 0;
        int firstDepth = 0, firstN = 0, firstUp = 0, firstSum = 0, firstFrom = 0, firstTo = 0;

        static Key shape(const Position&, Move);
        void publish();
        void learn(const Position&, const Stack*, Value, Value, Bound);
        Value apply(const Position&, const Stack*, Value, Depth, bool);
    } labLagged{};
    struct {
        bool active = false;
        u64 tested = 0, starts = 0, second = 0, pv = 0, cut = 0, all = 0, odd = 0;
        u64 inherited = 0, spent = 0, ranks = 0, depths = 0, scouts = 0, raised = 0;
        std::array<u64, 7> levels{};
        std::array<u64, 4> charges{};
    } labLattice{};
    Lab::Fates labFates{};
    struct {
        bool active = false;
        int home = 0, away = 0;
        u64 seen = 0, tested = 0, gain = 0, charge = 0, late = 0;
        struct Sample {
            int ply = 0, red = 0, black = 0, turn = 0, ours = 0, theirs = 0, before = 0, after = 0;
        } first[2]{};
    } labRunway{};
    struct {
        struct Continuation {
            Move move = Move::none(), reply = Move::none();
            u64 nodes = 0;
        };
        struct Branch : Continuation {
            std::array<Continuation, 2> tails{};
        };
        std::array<Branch, 8> branches{};
        bool active = false, inside = false;
        u64 targets = 0, tested = 0, nodes = 0, visits = 0, used = 0, fallback = 0, full = 0;
    } labConditional{};
    struct {
        bool active = false;
        u64 tested = 0, visits = 0, used = 0, fallback = 0, full = 0;
    } labHorizon{};
    struct {
        bool active = false, inside = false;
        int used = 0;
        u64 tested = 0, odd = 0, first = 0, second = 0, failed = 0, empty = 0;
        u64 moves = 0, layers = 0, nodes = 0, clipped = 0;
    } labWitness{};
    // Path depth accounting for non-PV subtrees, reset on every go.
    struct {
        bool active = false;
        u64 tested = 0, units = 0, odd = 0, raised = 0, before = 0, after = 0;
    } labFrontier{};
    // Two exact root lines at each of D13..D16. Match by move, not PV rank.
    struct {
        struct Forecast {
            Move root = Move::none(), reply = Move::none();
        };
        std::array<Forecast, 8> prior{};
        std::array<bool, 2> used{};
        bool active = false;
        int saved = 0, tested = 0, alternate = 0, raised = 0;
        u64 nodes = 0;
    } labReply{};
    int   labInitiative = 0;
    int   labFocus = 0;
    u64   labDefenses = 0, labProgress = 0, labOrderNodes = 0;
    u64   labRing = 0, labEscort = 0;
    struct {
        Move  leader = Move::none(), challenger = Move::none();
        usize eligible = 0, tested = 0;
        bool  seen = false;
    } labRival{};
    struct {
        bool active = false;
        u64 eligible = 0, restored = 0, forks = 0;
    } labThreat{};
    struct {
        bool active = false;
        u64 eligible = 0, restored = 0;
    } labOpenContact{};
    struct {
        int ply = 0, majors = 0, pieces = 0;
        u64 hits = 0, units = 0;
    } labReserve{};
    struct {
        int  material[COLOR_NB]{}, rooks[COLOR_NB]{}, knights[COLOR_NB]{}, cannons[COLOR_NB]{};
        bool active = false;
        u64  hits = 0, saturated = 0, units = 0;
    } labTrade{};
    struct {
        int  guards[COLOR_NB]{}, majors = 0, attackers = 0;
        bool active = false;
        u64  hits = 0, units = 0;
    } labBreach{};
    bool  labEndgame = false;
    u64   labRestored = 0;
    struct {
        usize reduced, low, near;
        Depth maxReduction;
        u64   nodes;
    } labRootLmr{};
    static constexpr usize LAB_ROOT_RECHECK_LIMIT = 2;
    struct {
        bool enabled;
        std::array<usize, 2> counts;
        usize raised;
        u64   nodes;
        ValueList<Move, LAB_ROOT_RECHECK_LIMIT> tried;
    } labRootRecheck{};
    struct {
        bool enabled;
        u64 searched, cutoffs;
    } labQuietChecks{};

    Position  rootPos;
    StateInfo rootState;
    RootMoves rootMoves;
    Depth     rootDepth;

    PVMoves lastIterationIdxPV;

    usize                     threadIdx, numaThreadIdx, numaTotal;
    NumaReplicatedAccessToken numaAccessToken;

    // The main thread has a SearchManager, the others have a nullptr
    std::unique_ptr<SearchManager> manager;

    const OptionsMap&                                        options;
    ThreadPool&                                              threads;
    TranspositionTable&                                      tt;
    const LazyNumaReplicatedSystemWide<Eval::NNUE::Network>& network;

    // Used by NNUE
    Eval::NNUE::AccumulatorStack  accumulatorStack;
    Eval::NNUE::AccumulatorCaches refreshTable;

    friend class Stockfish::ThreadPool;
    friend class SearchManager;
};

struct ConthistBonus {
    int index;
    int weight;
};


}  // namespace Search

}  // namespace Stockfish

#endif  // #ifndef SEARCH_H_INCLUDED
