#include "physopt/core/parameter.hpp"
#include "core/validation.hpp"

#include <limits>
#include <utility>

namespace physopt {

ParameterView::ParameterView() : table_(std::make_shared<const Table>()) {}

ParameterView::ParameterView(std::shared_ptr<const Table> table, std::uint64_t version)
    : version_(version), table_(std::move(table)) {}

const Vector& ParameterView::at(const std::string& name) const {
    const auto it = table_->find(name);
    if (it == table_->end()) {
        throw std::out_of_range("unknown parameter: " + name);
    }
    return *it->second;
}

void Parameters::set(std::string name, Vector value) {
    detail::require_name(name);
    if (!value.allFinite()) {
        throw std::invalid_argument("parameter must be finite: " + name);
    }
    auto data = std::make_shared<const Vector>(std::move(value));
    std::lock_guard<std::mutex> lock(mutex_);
    auto next = std::make_shared<ParameterView::Table>(*current_.table_);
    (*next)[std::move(name)] = std::move(data);
    if (current_.version() == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("parameter version exhausted");
    }
    current_ = ParameterView(std::move(next), current_.version() + 1);
}

ParameterView Parameters::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return current_;
}

}  // namespace physopt
