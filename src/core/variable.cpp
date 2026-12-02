#include "physopt/core/variable.hpp"
#include "core/validation.hpp"

#include <algorithm>
#include <utility>

namespace physopt {

Variable::Variable(std::string name, Shape shape, Vector initial, std::optional<Bounds> bounds)
    : name_(std::move(name)), shape_(std::move(shape)), initial_(std::move(initial)),
      bounds_(bounds ? std::move(*bounds) : Bounds::unbounded(initial_.size())) {
    detail::require_name(name_);
    detail::require_input(initial_, shape_size(shape_), "initial value");
    detail::require_size(bounds_.size(), dimension(), "variable bounds");
    if ((initial_.array() < bounds_.lower().array()).any()
        || (initial_.array() > bounds_.upper().array()).any()) {
        throw std::invalid_argument("initial value violates bounds for " + name_);
    }
}

Index Variable::flat_index(const Shape& coordinates) const {
    if (coordinates.size() != shape_.size()) {
        throw std::invalid_argument("coordinate rank differs from variable rank");
    }
    Index index = 0;
    for (std::size_t axis = 0; axis < shape_.size(); ++axis) {
        if (coordinates[axis] < 0 || coordinates[axis] >= shape_[axis]) {
            throw std::out_of_range("coordinate outside variable shape");
        }
        index = index * shape_[axis] + coordinates[axis];
    }
    return index;
}

Index VariableLayout::dimension() const noexcept {
    if (entries_.empty()) {
        return 0;
    }
    const auto& last = entries_.back();
    return last.offset + last.variable.dimension();
}

void VariableLayout::add(Variable variable) {
    for (const auto& entry : entries_) {
        if (entry.variable.name() == variable.name()) {
            throw std::invalid_argument("duplicate variable: " + variable.name());
        }
    }
    const Index start = dimension();
    checked_size_sum(start, variable.dimension());
    entries_.push_back({start, std::move(variable)});
}

const VariableLayout::Entry& VariableLayout::find(const std::string& name) const {
    const auto it = std::find_if(entries_.begin(), entries_.end(),
        [&](const Entry& entry) { return entry.variable.name() == name; });
    if (it == entries_.end()) {
        throw std::out_of_range("unknown variable: " + name);
    }
    return *it;
}

const Variable& VariableLayout::variable(const std::string& name) const {
    return find(name).variable;
}

Index VariableLayout::offset(const std::string& name) const {
    return find(name).offset;
}

Vector VariableLayout::initial() const {
    Vector result(dimension());
    for (const auto& entry : entries_) {
        result.segment(entry.offset, entry.variable.dimension()) = entry.variable.initial();
    }
    return result;
}

Bounds VariableLayout::bounds() const {
    Vector lower(dimension()), upper(dimension());
    for (const auto& entry : entries_) {
        const auto& bounds = entry.variable.bounds();
        lower.segment(entry.offset, bounds.size()) = bounds.lower();
        upper.segment(entry.offset, bounds.size()) = bounds.upper();
    }
    return {std::move(lower), std::move(upper)};
}

bool VariableLayout::has_finite_bound() const {
    return std::any_of(entries_.begin(), entries_.end(), [](const Entry& entry) {
        return entry.variable.bounds().has_finite_bound();
    });
}

Vector VariableLayout::pack(const std::vector<Vector>& blocks) const {
    if (blocks.size() != entries_.size()) {
        throw std::invalid_argument("wrong number of variable blocks");
    }
    Vector result(dimension());
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        const auto& entry = entries_[i];
        detail::require_size(blocks[i].size(), entry.variable.dimension(), "variable block");
        result.segment(entry.offset, blocks[i].size()) = blocks[i];
    }
    return result;
}

Vector VariableLayout::block(const Vector& packed, const std::string& name) const {
    detail::require_size(packed.size(), dimension(), "packed vector");
    const auto& entry = find(name);
    return packed.segment(entry.offset, entry.variable.dimension());
}

}  // namespace physopt
