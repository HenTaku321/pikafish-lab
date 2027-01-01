/*
  Root-oriented finite-horizon estimates for non-terminal positions.
  Stockfish / Pikafish lab. Distributed under the GNU GPL v3 or later.
*/
#ifndef LAB_FATES_H_INCLUDED
#define LAB_FATES_H_INCLUDED

#include <algorithm>
#include <array>
#include <cstdlib>
#include <string>

#include "position.h"
#include "types.h"

namespace Stockfish::Lab {

struct Fates {
    bool active = false;
    // Row 0 is the pooled control. Each other row has the same score anchors.
    std::array<std::array<int, 9>, 13> utility{};
    u64 tag = 0, seen = 0, tested = 0, other = 0, gain = 0, cost = 0;
    std::array<u64, 4> periods{};
    struct Example {
        int ply = 0, red = 0, black = 0, majors = 0, raw = 0, band = 0, before = 0, after = 0;
    };
    std::array<Example, 2> first{};

    bool parse(const std::string& wire) {
        *this = Fates{};
        if (wire == "off")
            return true;
        if (wire.size() != 3 + 13 * 9 * 8 || wire.compare(0, 3, "v1:"))
            return false;
        auto digit = [](char c) {
            if (c >= '0' && c <= '9')
                return int(c - '0');
            return c >= 'a' && c <= 'f' ? 10 + c - 'a' : -1;
        };
        usize offset = 3;
        constexpr int pay[] = {256, 0, -384, -320};
        for (auto& row : utility)
            for (auto& point : row)
            {
                int sum = 0;
                for (int weight : pay)
                {
                    int hi = digit(wire[offset++]);
                    int lo = digit(wire[offset++]);
                    if (std::min(hi, lo) < 0)
                        return false;
                    int n = 16 * hi + lo;
                    sum += n;
                    point += n * weight;
                    tag = tag * 257 + n;
                }
                if (sum != 255)
                    return false;
            }
        active = true;
        return true;
    }

    Value apply(const Position& pos, Value raw, int sign, int majors, Value v) {
        const int stage = pos.lab_fate_stage();
        if (stage < 0)
            return v;
        ++seen;
        const int fade = std::clamp(576 - std::abs(raw), 0, 192);
        if (!fade)
            return v;
        const int b = 1 + 3 * stage + int(majors >= 5) + int(majors >= 9);
        const int x = std::clamp(384 + sign * raw, 0, 768);
        const int i = std::min(7, x / 96), frac = x - i * 96;
        // Distribute the dot product over interpolation. Never round a
        // probability or either arm separately. Numerator fits in int32.
        const int left = utility[b][i] - utility[0][i];
        const int right = utility[b][i + 1] - utility[0][i + 1];
        const int delta = (left * (96 - frac) + right * frac) / (255 * 96);
        const int change = std::clamp(delta, -192, 192) * fade / 192;
        if (!change)
            return v;
        const Value adjusted = v + sign * change;
        auto& sample = first[sign < 0];
        if (!sample.raw)
            sample = {pos.game_ply(), pos.lab_natural_count(WHITE), pos.lab_natural_count(BLACK),
                      majors, raw + 1024, b, v + 65536, adjusted + 65536};
        ++tested;
        ++periods[stage];
        other += sign < 0;
        gain += std::max(0, change);
        cost += std::max(0, -change);
        return adjusted;
    }

    std::string trace() const {
        std::string result;
        auto field = [&](const std::string& key, u64 n) {
            result += " " + key + "=" + std::to_string(n);
        };
        field("active", active);
        field("tag", tag);
        field("seen", seen);
        field("tested", tested);
        field("other", other);
        field("gain", gain);
        field("cost", cost);
        for (usize i = 0; i < periods.size(); ++i)
            field("period" + std::to_string(i), periods[i]);
        for (usize i = 0; i < first.size(); ++i)
        {
            const auto id = std::to_string(i);
            const auto& s = first[i];
            field("ply" + id, s.ply);
            field("red" + id, s.red);
            field("black" + id, s.black);
            field("majors" + id, s.majors);
            field("raw" + id, s.raw);
            field("band" + id, s.band);
            field("before" + id, s.before);
            field("after" + id, s.after);
        }
        return result;
    }
};

}  // namespace Stockfish::Lab
#endif
