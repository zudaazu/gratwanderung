// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Dario Romaniello
// What runs next: shuffled bags, and the rounds of the transition phase.
#pragma once

#include "common.hpp"

#include <algorithm>
#include <vector>

// A quarter of the run, at most 15 minutes; none under 10 minutes: such a run needs its time to see every phase.
// duration 0: the run has no end.
inline double storm_opening_s(double duration) {
    if (duration <= 0) return 900;
    return duration < 600 ? 0 : std::min(900.0, duration / 4);
}

inline void shuffle(std::vector<int> &v, Rng &rng) {
    for (size_t i = v.size(); i > 1; i--) std::swap(v[i - 1], v[rng.next() % i]);
}

// Every item once, in random order; then all of them again in a new order.
class Bag {
public:
    Bag() = default;
    explicit Bag(int count) {
        for (int i = 0; i < count; i++) items_.push_back(i);
    }
    int next(Rng &rng) {
        if (left_.empty()) {
            left_ = items_;
            shuffle(left_, rng);
        }
        int v = left_.back();
        left_.pop_back();
        return v;
    }

private:
    std::vector<int> items_, left_;
};

// The sequence of phases. A round starts with every phase once, so even a short run sees them all: first those in `first`,
// in that order (the ones that find the most), then the others at random. The extra turns by weight follow, shuffled.
class PhaseBag {
public:
    PhaseBag(std::vector<int> phases, std::vector<int> weights, std::vector<int> first = {})
        : phases_(std::move(phases)), weights_(std::move(weights)), first_(std::move(first)) {}
    int round_length() const {
        int n = 0;
        for (int w : weights_) n += std::max(1, w);
        return n;
    }
    int next(Rng &rng) {
        if (phases_.size() == 1) return phases_[0];   // no random number is used
        if (queue_.empty()) {
            std::vector<int> once = phases_, extra;
            for (size_t i = 0; i < phases_.size(); i++)
                for (int k = 1; k < weights_[i]; k++) extra.push_back(phases_[i]);
            shuffle(once, rng);
            auto place = [&](int p) { return std::find(first_.begin(), first_.end(), p) - first_.begin(); };
            std::stable_sort(once.begin(), once.end(), [&](int a, int b) { return place(a) < place(b); });
            shuffle(extra, rng);
            queue_.assign(extra.rbegin(), extra.rend());            // taken from the back: `once` comes first
            queue_.insert(queue_.end(), once.rbegin(), once.rend());
        }
        int v = queue_.back();
        queue_.pop_back();
        return v;
    }

private:
    std::vector<int> phases_, weights_, first_, queue_;
};

// Every core sleeps; then light code may start; then heavy work may arrive; then one core may go on alone with
// light code. At least one of the two loads is in it. A step that is not in it has the length 0.
struct TransitionRound {
    double idle_s = 0, light_s = 0, heavy_s = 0, after_s = 0;
    std::vector<int> light;       // the cores with light code: they keep it when the heavy work arrives on other cores
    bool bursts = false;          // the light code comes in short bursts, with the core asleep between them
    std::vector<int> heavy;       // the cores on which the heavy work arrives
    bool storm = false;           // a process storm, not the threads of the test
    int after = -1;               // the core that goes on with light code when the heavy work stops
};

inline TransitionRound transition_round(int cores, Rng &rng) {
    TransitionRound r;
    std::vector<int> order;
    for (int c = 0; c < cores; c++) order.push_back(c);
    shuffle(order, rng);
    // From a sleep too short for the clock and the voltage to follow, to one in which the whole CPU has settled.
    r.idle_s = rng.loguni(0.003, 2);
    const bool heavy = rng.uni() >= 0.15;
    if (!heavy || rng.uni() < 0.6) {
        r.light_s = rng.loguni(0.001, 0.5);
        r.bursts = rng.uni() < 0.5;
        // with more cores busy none runs at its highest clock
        r.light.assign(order.begin(), order.begin() + (cores > 2 ? rng.range(1, 2) : 1));
    }
    if (!heavy) return r;
    const double u = rng.uni();
    if (u < 0.4) {
        const bool same = r.light.empty() || cores == 1 || rng.uni() < 0.5;
        r.heavy = {order[same ? 0 : r.light.size()]};
    } else if (u < 0.7) {
        for (int c : order)
            if (rng.next() & 1) r.heavy.push_back(c);
        if (r.heavy.empty()) r.heavy.push_back(order.back());
    } else {
        r.heavy = order;
    }
    std::sort(r.heavy.begin(), r.heavy.end());
    // A process takes its memory first and only then runs its kernel: a storm is longer.
    r.storm = rng.uni() < 0.5;
    r.heavy_s = r.storm ? rng.loguni(0.2, 1.5) : rng.loguni(0.002, 1);
    if (rng.uni() < 0.5) {
        r.after_s = rng.loguni(0.001, 0.5);
        r.after = !r.light.empty() && rng.uni() < 0.5 ? r.light[0] : r.heavy[rng.next() % r.heavy.size()];
    }
    return r;
}
