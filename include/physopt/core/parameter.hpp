#pragma once

#include "physopt/core/types.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>

namespace physopt {

// An owning, immutable snapshot. A reference returned by at() is valid while
// this version is held. A missing key throws out_of_range.
class ParameterView {
public:
    ParameterView();
    std::uint64_t version() const noexcept { return version_; }  // local to one Parameters container
    bool same_snapshot(const ParameterView& other) const noexcept { return table_ == other.table_; }
    const Vector& at(const std::string& name) const;

private:
    using Table = std::map<std::string, std::shared_ptr<const Vector>>;
    ParameterView(std::shared_ptr<const Table> table, std::uint64_t version);
    std::uint64_t version_ = 0;
    std::shared_ptr<const Table> table_;
    friend class Parameters;
};

// Named finite vectors, independent of the decision-variable layout.
// Each set publishes one version. Readers and writers may run concurrently.
class Parameters {
public:
    void set(std::string name, Vector value);
    ParameterView snapshot() const;

private:
    mutable std::mutex mutex_;
    ParameterView current_;
};

}  // namespace physopt
