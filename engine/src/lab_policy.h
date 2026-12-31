// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "search.h"
#include <string>

namespace Stockfish::Lab {

// The standalone UCI loop waits for workers to finish before changing options.
bool load(const std::string& path);
bool enabled(const OptionsMap& options);
int  major_count(const Position& pos);
bool near_equal(Position& root, const Search::RootMoves& moves, const OptionsMap& options,
                bool completed);
int choose(Position& root, const Search::RootMoves& moves, const OptionsMap& options,
           bool completed, bool veto = false);

}  // namespace Stockfish::Lab
