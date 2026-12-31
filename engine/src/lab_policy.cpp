// SPDX-License-Identifier: GPL-3.0-or-later
#include "lab_policy.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <memory>
#include <string>
#include <type_traits>

#include "misc.h"
#include "movegen.h"
#include "position.h"
#include "uci.h"
#include "ucioption.h"

namespace Stockfish::Lab {
namespace {
constexpr int Actions = 2086;
constexpr int Squares = 90;

// PFLAB001: little endian uint16 action map and float32 row-major tensors.
struct Policy {
    std::array<uint16_t, Actions> code;
    float w[1260][64], b[64], v[64][32], c[32], u[32][Actions], d[Actions];

    int index(Move move, Color side) const {
        auto sq = [side](Square s) { return side == WHITE ? s : flip_rank(s); };
        int target = sq(move.from_sq()) * Squares + sq(move.to_sq());
        auto it = std::lower_bound(code.begin(), code.end(), target);
        return it != code.end() && *it == target ? int(it - code.begin()) : -1;
    }

    std::array<float, 32> hidden(const Position& pos) const {
        float first[64];
        std::copy_n(b, 64, first);
        const Color side = pos.side_to_move();
        for (int i = 0; i < Squares; ++i)
        {
            Piece pc = pos.piece_on(Square(i));
            if (pc == NO_PIECE)
                continue;
            const int plane = int(type_of(pc)) - 1 + 7 * (color_of(pc) != side);
            const int sq = side == WHITE ? i : int(flip_rank(Square(i)));
            for (int j = 0; j < 64; ++j)
                first[j] += w[plane * Squares + sq][j];
        }
        std::array<float, 32> second;
        for (int j = 0; j < 32; ++j)
        {
            float sum = c[j];
            for (int k = 0; k < 64; ++k)
                sum += std::max(0.f, first[k]) * v[k][j];
            second[j] = std::max(0.f, sum);
        }
        return second;
    }

    float logit(const std::array<float, 32>& h, int id) const {
        float sum = d[id];
        for (int k = 0; k < 32; ++k)
            sum += h[k] * u[k][id];
        return sum;
    }
};

std::unique_ptr<Policy> policy;

bool safe_second(Position& pos, Move m) {
    StateInfo next;
    pos.do_move(m, next);
    Value ruling = VALUE_NONE;
    bool ok = !pos.rule_judge(ruling, 1) && ruling == VALUE_NONE;
    for (auto* prior = next.previous; ok && prior; prior = prior->previous)
        ok = prior->key != next.key;
    pos.undo_move(m);
    return ok;
}

// RootMove objects carry their old scores through the final stable_sort.
// Look up the *same move*, not the old line at index 1. A new entrant, a
// missing score or a mate is not a second ordinary near-equality observation.
int prior_gap(const Position& pos, const Search::RootMoves& lines) {
    if (!lines[1].previousScoreExact)
        return -1;
    int exact = 0;
    Value best = -VALUE_INFINITE;
    for (const auto& rm : lines)
        if (rm.previousScoreExact)
        {
            if (!is_valid(rm.previousScore) || is_decisive(rm.previousScore))
                return -1;
            ++exact;
            best = std::max(best, rm.previousScore);
        }
    if (exact != 2)
        return -1;
    return UCIEngine::to_cp(best, pos) - UCIEngine::to_cp(lines[1].previousScore, pos);
}

// Only inspect our own completed PVs. No opponent engine or game source is consulted.
struct Features {
    int x = -1, y = -1;  // replies/safe replies (1), own majors/invaders (2)
};

Features measure(Position& pos, const Search::RootMove& line, int mode) {
    const Color us = pos.side_to_move();
    const usize length = mode == 1 ? 1 : 4;
    if (line.pv.size() < length)
        return {};

    std::array<StateInfo, 4> states;
    Features out;
    usize made = 0;
    while (made < length)
    {
        Move m = line.pv[made];
        if (!MoveList<LEGAL>(pos).contains(m))
            break;
        pos.do_move(m, states[made]);
        ++made;
        Value v = VALUE_NONE;
        if (pos.rule_judge(v, int(made)) || v != VALUE_NONE)
            break;
        MoveList<LEGAL> replies(pos);
        if (!replies.size())
            break;
        if (mode == 1)
        {
            out = {int(replies.size()), 0};
            for (Move reply : replies)
                out.y += pos.see_ge(reply);
        }
        else if (made == length)
        {
            out = {pos.count<ROOK>(us) + pos.count<KNIGHT>(us) + pos.count<CANNON>(us), 0};
            auto attackers = pos.pieces(us, ROOK, KNIGHT, CANNON, PAWN);
            out.y = popcount(attackers & HalfBB[~us]);
        }
    }
    while (made)
        pos.undo_move(line.pv[--made]);
    return out;
}

// Bias is measured in half-logit units; +1 favors PV2, -1 favors PV1.
int preference(int mode, Features first, Features second) {
    if (first.x < 0 || second.x < 0)
        return 0;
    if (mode == 1 && std::min(first.x, second.x) >= 2 && std::abs(first.y - second.y) >= 3)
        return first.y > second.y ? 1 : -1;
    if (mode == 2)
    {
        if (second.x >= first.x && second.y > first.y)
            return 1;
        if (first.x >= second.x && first.y > second.y)
            return -1;
    }
    return 0;
}

// A reproducible uniform variate, independent of thread scheduling and search time.
double draw(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return double((x ^ (x >> 31)) >> 11) * 0x1.0p-53;
}

template<typename T>
bool read_field(std::ifstream& f, T& x) {
    return bool(f.read(reinterpret_cast<char*>(&x), sizeof x));
}

template<typename T>
bool valid(const T& x) {
    if constexpr (std::is_array_v<T>)
    {
        for (auto& y : x)
            if (!valid(y))
                return false;
        return true;
    }
    else
        return std::isfinite(x) && std::abs(x) <= 1024.f;
}
}  // namespace

bool load(const std::string& path) {
    policy.reset();
    if (path.empty())
        return true;
    std::ifstream f(path_from_utf8(path), std::ios::binary);
    char magic[8];
    auto p = std::make_unique<Policy>();
    if (!read_field(f, magic) || std::string(magic, 8) != "PFLAB001" || !read_field(f, p->code)
        || !read_field(f, p->w) || !read_field(f, p->b) || !read_field(f, p->v)
        || !read_field(f, p->c) || !read_field(f, p->u) || !read_field(f, p->d)
        || f.peek() != std::ifstream::traits_type::eof() || p->code.back() >= Squares * Squares
        || !std::is_sorted(p->code.begin(), p->code.end())
        || std::adjacent_find(p->code.begin(), p->code.end()) != p->code.end()
        || !valid(p->w) || !valid(p->b) || !valid(p->v) || !valid(p->c) || !valid(p->u) || !valid(p->d))
        return false;
    policy = std::move(p);
    return true;
}

bool enabled(const OptionsMap& options) { return policy && int(options["LabPolicyWeight"]) > 0; }

int major_count(const Position& pos) {
    return pos.count<ROOK>() + pos.count<KNIGHT>() + pos.count<CANNON>();
}

static bool ordinary(const Search::RootMoves& lines, bool completed) {
    return completed && lines.size() >= 2 && !lines[0].is_inexact() && !lines[1].is_inexact()
        && !is_decisive(lines[0].uciScore) && !is_decisive(lines[1].uciScore)
        && lines[0].score != -VALUE_INFINITE && lines[1].score != -VALUE_INFINITE;
}

bool near_equal(Position& pos, const Search::RootMoves& lines, const OptionsMap& opts, bool completed) {
    if (!ordinary(lines, completed) || major_count(pos) <= 2 || pos.checkers())
        return false;
    const int top = UCIEngine::to_cp(lines[0].uciScore, pos);
    const int gap = top - UCIEngine::to_cp(lines[1].uciScore, pos);
    return top >= 0 && top <= int(opts["LabMaxTopCp"]) && gap >= 0
        && gap <= int(opts["LabNearEqualCp"]) && safe_second(pos, lines[1].pv[0]);
}

int choose(Position& pos, const Search::RootMoves& lines, const OptionsMap& opts, bool completed,
           bool veto) {
    if (!enabled(opts))
        return 0;
    const bool two = ordinary(lines, completed);
    const int i = policy->index(lines[0].pv[0], pos.side_to_move());
    const int j = two ? policy->index(lines[1].pv[0], pos.side_to_move()) : -1;
    if (i < 0 || (two && j < 0))
    {
        sync_cout << "info string ERROR LabPolicy action missing" << sync_endl;
        return 0;
    }
    const auto h = policy->hidden(pos);
    const double a = policy->logit(h, i);
    const double b = two ? policy->logit(h, j) : 0.;
    const int top = two ? UCIEngine::to_cp(lines[0].uciScore, pos) : 0;
    const int gap = two ? top - UCIEngine::to_cp(lines[1].uciScore, pos) : 0;
    // Still infer both logits in sparse endings. Avoid spending style choices
    // on shuffling when the board has at most two rooks, cannons or knights.
    const int majors = major_count(pos);
    const int limit = opts["LabNearEqualCp"];
    bool eligible = near_equal(pos, lines, opts, completed) && !veto;
    if (int(opts["LabFocus"]) & 64)
    {
        // A veto only: do not change search, logits, the seeded draw or the
        // final score window. Widening and sparse play keep the old behavior.
        const bool test = eligible && majors > 4 && int(opts["MultiPV"]) == 2;
        const int prior = test ? prior_gap(pos, lines) : -1;
        const bool blocked = test && (prior < 0 || prior > limit);
        sync_cout << "info string lab-agreement base=" << int(eligible) << " limit=" << limit
                  << " prior=" << prior << " blocked=" << int(blocked) << sync_endl;
        eligible &= !blocked;
    }
    const int mode = opts["LabPractical"];
    Features first, second;
    if (eligible && (mode == 1 || mode == 2))
    {
        first = measure(pos, lines[0], mode);
        second = measure(pos, lines[1], mode);
    }
    const int bias = preference(mode, first, second);
    const double delta = (b - a) * int(opts["LabPolicyWeight"]) / 100.
                       - double(gap) / int(opts["LabTau"]) + 0.5 * bias;
    const double p2 = eligible ? 1. / (1. + std::exp(-std::clamp(delta, -60., 60.))) : 0.;
    const int pick = draw(uint64_t(pos.key()) ^ uint64_t(int(opts["LabSeed"]))) < p2;
    sync_cout << "info string lab policy=1 eligible=" << int(eligible) << " pick=" << pick
              << " i=" << i << " j=" << j << " a=" << a << " b=" << b << " p2=" << p2
              << " majors=" << majors << " bias=" << bias
              << " x1=" << first.x << " y1=" << first.y << " x2=" << second.x
              << " y2=" << second.y << sync_endl;
    return pick;
}
}  // namespace Stockfish::Lab
