#pragma once

#include "physopt/core/types.hpp"

namespace physopt {

// Componentwise closed intervals, including empty collections of intervals.
// Invalid sizes, NaN, +inf lower bounds, -inf upper bounds and reversed bounds
// throw invalid_argument. Equal finite endpoints represent a fixed value.
class Bounds {
public:
    Bounds(Vector lower, Vector upper);
    static Bounds unbounded(Index size);

    Index size() const noexcept { return lower_.size(); }
    const Vector& lower() const noexcept { return lower_; }
    const Vector& upper() const noexcept { return upper_; }
    bool has_finite_bound() const;

private:
    Vector lower_;
    Vector upper_;
};

}  // namespace physopt
