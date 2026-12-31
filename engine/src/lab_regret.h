// Copyright (C) 2026 Pikafish Lab contributors
// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef LAB_REGRET_H_INCLUDED
#define LAB_REGRET_H_INCLUDED

#include <algorithm>
#include <array>
#include <cstdlib>
#include <string>
#include "nnue/nnue_architecture.h"

namespace Stockfish::Lab {

// Small, independent head over the normal serialized fc_2 inputs. No network
// writes, opponent queries, extra passes, terminal values or root score edits.
struct RegretHead {
    static constexpr int Width = 128;
    static constexpr int BiasZero = 1 << 22;
    std::array<int, Width> weights{};
    int bias = 0;
    bool enabled = false, active = false;
    u64 seen = 0, tested = 0, units = 0;
    int firstValue = 0, firstDot = 0, firstCost = 0;
    std::string sample = "-";

    bool parse(const std::string& text) {
        *this = {};
        if (text == "off")
            return true;
        if (text.size() != 11 + Width * 2 || text.compare(0, 3, "r1:"))
            return false;
        const std::string digits = "0123456789abcdef";
        unsigned int value = 0;
        for (usize i = 3; i < text.size(); ++i)
        {
            const auto digit = digits.find(text[i]);
            if (digit == std::string::npos)
                return false;
            value = (value << 4) | unsigned(digit);
            if (i == 10)
            {
                if (value >= 2 * BiasZero)
                    return false;
                bias = int(value) - BiasZero;
                value = 0;
            }
            else if (i >= 12 && i % 2 == 0)
            {
                if (value == 255)
                    return false;
                weights[(i - 12) / 2] = int(value) - 127;
                value = 0;
            }
        }
        enabled = std::any_of(weights.begin(), weights.end(), [](int w) { return w != 0; });
        return enabled;
    }

    int cost(const Eval::NNUE::ValueSample& row, int value) {
        static_assert(sizeof(row.inputs) == Width);
        ++seen;
        if (std::abs(value) >= 360)
            return 0;
        int sum = bias;
        for (int i = 0; i < Width; ++i)
            sum += weights[i] * row.inputs[i];
        const int capped = std::min(24, (std::max(0, sum) + 128) / 256);
        const int charge = capped * std::min(240, 360 - std::abs(value)) / 240;
        if (charge && !tested)
        {
            constexpr char digits[] = "0123456789abcdef";
            sample.clear();
            for (auto v : row.inputs)
            {
                sample += digits[v >> 4];
                sample += digits[v & 15];
            }
            firstValue = value;
            firstDot = sum;
            firstCost = charge;
        }
        tested += charge != 0;
        units += charge;
        return charge;
    }
};

}  // namespace Stockfish::Lab
#endif
