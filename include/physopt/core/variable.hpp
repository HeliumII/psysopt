#pragma once

#include "physopt/core/bounds.hpp"

#include <optional>
#include <string>
#include <vector>

namespace physopt {

// Owns its name, shape, flat initial value and bounds. The last axis varies fastest.
// An initial value must be finite, correctly sized and inside its bounds.
class Variable {
public:
    Variable(std::string name, Shape shape, Vector initial,
             std::optional<Bounds> bounds = std::nullopt);

    const std::string& name() const noexcept { return name_; }
    const Shape& shape() const noexcept { return shape_; }
    Index dimension() const noexcept { return initial_.size(); }
    const Vector& initial() const noexcept { return initial_; }
    const Bounds& bounds() const noexcept { return bounds_; }
    // Rank mismatch throws invalid_argument. Invalid coordinates throw out_of_range.
    Index flat_index(const Shape& coordinates) const;

private:
    std::string name_;
    Shape shape_;
    Vector initial_;
    Bounds bounds_;
};

// Registration order defines offsets. All returned vectors own their storage.
class VariableLayout {
public:
    void add(Variable variable);
    std::size_t block_count() const noexcept { return entries_.size(); }
    const Variable& variable_at(std::size_t index) const { return entries_.at(index).variable; }
    Index dimension() const noexcept;
    const Variable& variable(const std::string& name) const;  // valid until the next add
    Index offset(const std::string& name) const;
    Vector initial() const;
    Bounds bounds() const;
    bool has_finite_bound() const;

    // Mapping checks sizes only. Unknown names throw out_of_range.
    Vector pack(const std::vector<Vector>& blocks) const;
    Vector block(const Vector& packed, const std::string& name) const;

private:
    struct Entry {
        Index offset;
        Variable variable;
    };
    const Entry& find(const std::string& name) const;
    std::vector<Entry> entries_;
};

}  // namespace physopt
