// Copyright (C) 2026 Pikafish Lab contributors
// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef LAB_RETURN_H_INCLUDED
#define LAB_RETURN_H_INCLUDED

#include <algorithm>
#include <array>
#include <cstdlib>
#include <string>
#include "position.h"

namespace Stockfish::Lab {

// Shared integer model, evaluated relative to the search root. No history
// lookups, file I/O, mutable weights or extra searches in the tree.
struct ReturnHead {
    using Row = std::array<int, 24>;
    Row weights{}, anchor{};
    int origin = 0;
    u64 hits = 0, units = 0;
    bool active = false;

    bool parse(const std::string& text) {
        *this = {};
        if (text == "off")
            return true;
        if (text.size() != 3 + 2 * weights.size() || text.compare(0, 3, "v1:"))
            return false;
        const std::string digits = "0123456789abcdef";
        for (usize i = 0; i < weights.size(); ++i)
        {
            auto a = digits.find(text[3 + 2 * i]), b = digits.find(text[4 + 2 * i]);
            if (a == std::string::npos || b == std::string::npos || 16 * a + b > 64)
                return false;
            weights[i] = int(16 * a + b) - 32;
        }
        active = std::any_of(weights.begin(), weights.end(), [](int v) { return v != 0; });
        return active;
    }

    static Row features(const Position& pos, Color us) {
        Row x{};
        constexpr Bitboard Middle = FileDBB | FileEBB | FileFBB;
        int i = 0;
        for (Color c : {us, ~us})
        {
            const Bitboard advanced = HalfBB[~c];
            const Bitboard majors   = pos.pieces(c, ROOK, KNIGHT, CANNON) & advanced;
            const Bitboard pawns    = pos.pieces(c, PAWN) & advanced
                                     & ~(c == WHITE ? Rank9BB : Rank0BB);
            const Bitboard force    = majors | pawns;
            const Bitboard deep     = c == WHITE ? Rank7BB | Rank8BB | Rank9BB
                                                 : Rank0BB | Rank1BB | Rank2BB;
            x[i++] = pos.count<ROOK>(c);
            x[i++] = pos.count<KNIGHT>(c);
            x[i++] = pos.count<CANNON>(c);
            x[i++] = pos.count<PAWN>(c);
            x[i++] = pos.count<ADVISOR>(c) + pos.count<BISHOP>(c);
            x[i++] = popcount(majors);
            x[i++] = popcount(pawns);
            x[i++] = popcount(force & deep & (Middle | FileCBB | FileGBB));
            x[i++] = popcount(majors & Middle);
            x[i++] = (force & (FileABB | FileBBB | FileCBB)) && (force & (FileGBB | FileHBB | FileIBB));
            x[i++] = majors && pawns;
        }
        // Conservative natural-clock progress and slack before the external cap.
        // Neither changes any terminal decision.
        int clock = std::min(pos.lab_natural_count(WHITE), pos.lab_natural_count(BLACK));
        x[22] = std::clamp(clock / 12, 0, 8);
        x[23] = std::clamp((clock + 272 - pos.game_ply() - 76) / 4, 0, 8);
        return x;
    }

    int dot(const Row& x) const {
        int total = 0;
        for (usize i = 0; i < x.size(); ++i)
            total += weights[i] * x[i];
        return total;
    }

    void start(const Position& root, const std::string& text) {
        if (parse(text) && active)
        {
            anchor = features(root, root.side_to_move());
            origin = dot(anchor);
        }
    }

    std::string describe() const {
        std::string out;
        for (int v : anchor)
            out += std::to_string(v) + ",";
        out.pop_back();
        return out;
    }

    int offset(const Position& pos, Color us, Value v) {
        if (std::abs(v) >= 360)
            return 0;
        const int raw = dot(features(pos, us)) - origin;
        const int adj = std::clamp(raw, -48, 48) * std::min(240, 360 - std::abs(v)) / 240;
        hits += adj != 0;
        units += std::abs(adj);
        return adj;
    }
};

}  // namespace Stockfish::Lab
#endif
