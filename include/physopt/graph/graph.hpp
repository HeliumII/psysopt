#pragma once

#include "physopt/core/constraint.hpp"
#include "physopt/core/objective.hpp"

#include <cstdint>
#include <mutex>
#include <optional>

namespace physopt::graph {

struct NodeId {
    std::size_t index;
    std::uint64_t graph;
};

namespace detail {
struct Topology;
struct Selection;
}

class GraphPlan;
class GraphBuilder {
public:
    explicit GraphBuilder(Index input_size);
    ~GraphBuilder();
    GraphBuilder(const GraphBuilder&) = delete;
    GraphBuilder& operator=(const GraphBuilder&) = delete;

    NodeId variable(Index offset, Index size);
    NodeId parameter(std::string name, Index size);
    NodeId constant(Vector value);
    NodeId apply(std::shared_ptr<const Operator> op, std::vector<NodeId> parents,
                 std::vector<Index> port_sizes = {});
    // Allows an imported graph to wire forward references before compilation.
    void set_inputs(NodeId op, std::vector<NodeId> parents);
    GraphPlan compile(std::vector<NodeId> outputs) const;

private:
    std::unique_ptr<detail::Topology> graph_;
};

class GraphPlan {
public:
    Index input_size() const noexcept;
    Index output_size() const noexcept;
    OperatorCapabilities capabilities() const noexcept;
    // Select any outputs of the same immutable topology, in the supplied order.
    GraphPlan select(std::vector<NodeId> outputs) const;
    std::string describe() const;

private:
    friend class GraphBuilder;
    friend class ExecutionContext;
    friend class GraphCache;
    GraphPlan(std::shared_ptr<const detail::Topology> graph, std::vector<NodeId> outputs);
    std::shared_ptr<const detail::Topology> graph_;
    std::shared_ptr<const detail::Selection> selected_;
};

struct GraphDiagnostics {
    // Indexed by registration ID. Counts local Operator calls (including failed calls).
    std::vector<std::size_t> forward_calls, jvp_calls, vjp_calls;
    std::size_t cache_hits = 0;
};

class ExecutionContext {
public:
    ExecutionContext(GraphPlan plan, Vector x, ParameterView parameters);
    void reset(Vector x, ParameterView parameters);
    Vector forward();
    Vector jvp(const Vector& direction);
    Vector vjp(const Vector& weights);
    const GraphDiagnostics& diagnostics() const noexcept { return frame_.diagnostics; }

private:
    friend class GraphCache;
    struct Frame {
        Vector x;
        ParameterView parameters;
        std::vector<Vector> values;
        GraphDiagnostics diagnostics;
    };
    ExecutionContext(GraphPlan plan, Frame frame);
    void ensure_forward();
    void compute_forward();
    GraphPlan plan_;
    Frame frame_;
};

// Opt-in cross-call reuse for deterministic models. Overlapping calls lease independent contexts.
class GraphCache {
private:
    friend class GraphOperator;
    friend class GraphObjective;
    enum class Pass { Forward, Jvp, Vjp };
    Vector evaluate(const GraphPlan& plan, const Vector& x, const ParameterView& parameters,
                    Pass pass, const Vector* seed);
    std::mutex mutex_;
    struct Entry {
        std::weak_ptr<const detail::Topology> graph;
        ExecutionContext::Frame frame;
    };
    std::optional<Entry> last_;
};

class GraphOperator final : public Operator {
public:
    explicit GraphOperator(GraphPlan plan, std::shared_ptr<GraphCache> cache = {});
    OperatorCapabilities capabilities() const noexcept override;
private:
    Vector do_forward(const Vector&, const ParameterView&) const override;
    Vector do_jvp(const Vector&, const ParameterView&, const Vector&) const override;
    Vector do_vjp(const Vector&, const ParameterView&, const Vector&) const override;
    GraphPlan plan_;
    std::shared_ptr<GraphCache> cache_;
};

class GraphObjective final : public Objective {
public:
    explicit GraphObjective(GraphPlan scalar_plan, std::shared_ptr<GraphCache> cache = {});
    bool supports_gradient() const noexcept override;
private:
    double do_evaluate(const Vector&, const ParameterView&) const override;
    Vector do_gradient(const Vector&, const ParameterView&) const override;
    GraphOperator model_;
};

Constraint make_constraint(GraphPlan plan, Bounds bounds, std::shared_ptr<GraphCache> cache = {});

}  // namespace physopt::graph
