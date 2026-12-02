#include "physopt/graph/graph.hpp"
#include "physopt/graph/ports.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>
#include <sstream>
#include <utility>

namespace physopt::graph {
namespace detail {

enum class Kind { Variable, Parameter, Constant, Apply };

struct Node {
    Kind kind;
    Index size;
    Index offset = 0;
    std::string name;
    Vector constant;
    std::shared_ptr<const Operator> op;
    std::vector<NodeId> parents;
    std::vector<Index> ports;
};

struct Topology {
    Index inputs;
    std::uint64_t id;
    std::vector<Node> nodes;
    std::vector<std::size_t> order;
    std::vector<bool> active;
};

struct Selection {
    std::vector<std::size_t> order;
    std::vector<NodeId> outputs;
    Index size = 0;
    std::optional<std::size_t> missing_jvp, missing_vjp;
};

}  // namespace detail

namespace {
using detail::Kind;
using detail::Node;
using detail::Topology;

std::string label(std::size_t i) { return "graph node " + std::to_string(i); }

void check_size(Index n) {
    if (n <= 0) throw DimensionError("graph ports must have positive length");
}

void check_vector(const Vector& value, Index size, const char* role) {
    if (value.size() != size) throw DimensionError(std::string(role) + " has the wrong size");
    if (!value.allFinite()) throw NonFiniteResult(std::string(role) + " is not finite");
}

const Node& lookup(const Topology& graph, NodeId id) {
    if (id.graph != graph.id || id.index >= graph.nodes.size())
        throw std::invalid_argument(label(id.index) + " is not in this graph");
    return graph.nodes[id.index];
}

NodeId append(Topology& graph, Node node) {
    const NodeId result{graph.nodes.size(), graph.id};
    graph.nodes.push_back(std::move(node));
    return result;
}

void validate_ports(const std::vector<Index>& ports, const std::vector<Index>& actual, std::size_t id) {
    if (ports != actual) throw DimensionError(label(id) + " has incompatible parent port sizes");
}

void compile_order(Topology& g) {
    const auto n = g.nodes.size();
    std::vector<std::size_t> waiting(n);
    std::vector<std::vector<std::size_t>> children(n);
    std::priority_queue<std::size_t, std::vector<std::size_t>, std::greater<>> ready;
    for (std::size_t i = 0; i < n; ++i) {
        const auto& node = g.nodes[i];
        std::vector<Index> sizes;
        Index total = 0;
        for (auto parent : node.parents) {
            const auto& src = lookup(g, parent);
            children[parent.index].push_back(i);
            total = checked_size_sum(total, src.size);
            sizes.push_back(src.size);
        }
        if (node.op) {
            if (total != node.op->input_size()) throw DimensionError(label(i) + " has wrong packed input size");
            if (!node.ports.empty()) validate_ports(node.ports, sizes, i);
            if (const auto* layout = dynamic_cast<const PortLayout*>(node.op.get()))
                validate_ports(layout->port_sizes(), sizes, i);
        }
        waiting[i] = sizes.size();
        if (sizes.empty()) ready.push(i);
    }
    g.active.assign(n, false);
    while (!ready.empty()) {
        auto i = ready.top();
        ready.pop();
        g.order.push_back(i);
        const auto& node = g.nodes[i];
        g.active[i] = node.kind == Kind::Variable ||
                      std::any_of(node.parents.begin(), node.parents.end(),
                                  [&](NodeId p) { return g.active[p.index]; });
        for (auto child : children[i])
            if (--waiting[child] == 0) ready.push(child);
    }
    if (g.order.size() != n) {
        auto blocked = std::find_if(waiting.begin(), waiting.end(), [](auto v) { return v > 0; });
        throw std::invalid_argument("graph cycle blocks " + label(static_cast<std::size_t>(blocked - waiting.begin())));
    }
}

Vector pack(const std::vector<Vector>& values, const std::vector<NodeId>& ids, Index size) {
    Vector packed(size);
    Index offset = 0;
    for (auto id : ids) {
        const auto& value = values[id.index];
        packed.segment(offset, value.size()) = value;
        offset += value.size();
    }
    return packed;
}

template<class Work>
Vector at_node(std::size_t id, Work&& work) {
    try {
        return work();
    } catch (const DimensionError& e) {
        throw DimensionError(label(id) + ": " + e.what());
    } catch (const NonFiniteResult& e) {
        throw NonFiniteResult(label(id) + ": " + e.what());
    } catch (const UnsupportedCapability& e) {
        throw UnsupportedCapability(label(id) + ": " + e.what());
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& e) {
        throw std::runtime_error(label(id) + ": " + e.what());
    } catch (...) {
        throw std::runtime_error(label(id) + ": unknown callback error");
    }
}
}  // namespace

GraphBuilder::GraphBuilder(Index n) : graph_(std::make_unique<Topology>()) {
    check_size(n);
    static std::atomic<std::uint64_t> next_id{1};
    graph_->id = next_id.fetch_add(1, std::memory_order_relaxed);
    graph_->inputs = n;
}
GraphBuilder::~GraphBuilder() = default;

NodeId GraphBuilder::variable(Index offset, Index size) {
    check_size(size);
    if (offset < 0 || size > graph_->inputs || offset > graph_->inputs - size)
        throw DimensionError("variable slice outside graph inputs");
    for (const auto& node : graph_->nodes)
        if (node.kind == Kind::Variable && offset < node.offset + node.size && node.offset < offset + size)
            throw std::invalid_argument("variable slice overlaps a registered mapping; reuse the existing node");
    return append(*graph_, Node{Kind::Variable, size, offset});
}

NodeId GraphBuilder::parameter(std::string name, Index size) {
    check_size(size);
    if (name.empty()) throw std::invalid_argument("empty graph parameter name");
    Node node{Kind::Parameter, size};
    node.name = std::move(name);
    return append(*graph_, std::move(node));
}

NodeId GraphBuilder::constant(Vector value) {
    check_size(value.size());
    check_vector(value, value.size(), "graph constant");
    Node node{Kind::Constant, value.size()};
    node.constant = std::move(value);
    return append(*graph_, std::move(node));
}

NodeId GraphBuilder::apply(std::shared_ptr<const Operator> op, std::vector<NodeId> parents,
                           std::vector<Index> ports) {
    if (!op) throw std::invalid_argument("null graph operator");
    Node node{Kind::Apply, op->output_size()};
    node.op = std::move(op);
    node.parents = std::move(parents);
    node.ports = std::move(ports);
    return append(*graph_, std::move(node));
}

void GraphBuilder::set_inputs(NodeId id, std::vector<NodeId> parents) {
    if (lookup(*graph_, id).kind != Kind::Apply)
        throw std::invalid_argument(label(id.index) + " is a source node");
    graph_->nodes[id.index].parents = std::move(parents);
}

GraphPlan GraphBuilder::compile(std::vector<NodeId> outputs) const {
    auto copy = std::make_shared<Topology>(*graph_);
    compile_order(*copy);
    return GraphPlan(std::move(copy), std::move(outputs));
}

GraphPlan::GraphPlan(std::shared_ptr<const Topology> g, std::vector<NodeId> outputs) : graph_(std::move(g)) {
    if (outputs.empty()) throw std::invalid_argument("graph requires at least one output");
    auto s = std::make_shared<detail::Selection>();
    s->outputs = std::move(outputs);
    std::vector<bool> reachable(graph_->nodes.size(), false);
    for (auto id : s->outputs) {
        s->size = checked_size_sum(s->size, lookup(*graph_, id).size);
        reachable[id.index] = true;
    }
    for (auto it = graph_->order.rbegin(); it != graph_->order.rend(); ++it) {
        if (reachable[*it])
            for (auto p : graph_->nodes[*it].parents) reachable[p.index] = true;
    }
    for (auto i : graph_->order) {
        if (!reachable[i]) continue;
        s->order.push_back(i);
        const auto& node = graph_->nodes[i];
        if (graph_->active[i] && node.op) {
            const auto caps = node.op->capabilities();
            if (!caps.jvp && !s->missing_jvp) s->missing_jvp = i;
            if (!caps.vjp && !s->missing_vjp) s->missing_vjp = i;
        }
    }
    selected_ = std::move(s);
}

Index GraphPlan::input_size() const noexcept { return graph_->inputs; }
Index GraphPlan::output_size() const noexcept { return selected_->size; }
OperatorCapabilities GraphPlan::capabilities() const noexcept {
    return {!selected_->missing_jvp, !selected_->missing_vjp, false};
}
GraphPlan GraphPlan::select(std::vector<NodeId> outputs) const { return GraphPlan(graph_, std::move(outputs)); }

std::string GraphPlan::describe() const {
    std::ostringstream out;
    out << "graph inputs=" << input_size() << " outputs=" << output_size() << '\n';
    for (auto i : selected_->order) {
        const auto& n = graph_->nodes[i];
        out << "node=" << i << " size=" << n.size << " parents=";
        for (auto p : n.parents) out << p.index << ' ';
        out << " variable_dependent=" << graph_->active[i] << '\n';
    }
    out << "output_nodes=";
    for (auto id : selected_->outputs) out << id.index << ' ';
    out << '\n';
    if (selected_->missing_jvp) out << "missing_jvp=" << *selected_->missing_jvp << '\n';
    if (selected_->missing_vjp) out << "missing_vjp=" << *selected_->missing_vjp << '\n';
    return out.str();
}

ExecutionContext::ExecutionContext(GraphPlan plan, Vector x, ParameterView p) : plan_(std::move(plan)) {
    reset(std::move(x), std::move(p));
}

ExecutionContext::ExecutionContext(GraphPlan plan, Frame frame)
    : plan_(std::move(plan)), frame_(std::move(frame)) {}

void ExecutionContext::reset(Vector x, ParameterView p) {
    check_vector(x, plan_.input_size(), "graph input");
    const auto n = plan_.graph_->nodes.size();
    Frame next{std::move(x), std::move(p), std::vector<Vector>(n),
               {std::vector<std::size_t>(n), std::vector<std::size_t>(n), std::vector<std::size_t>(n), 0}};
    frame_ = std::move(next);
}

void ExecutionContext::ensure_forward() {
    try {
        compute_forward();
    } catch (...) {
        // A retry starts a fresh sweep; keep attempted-call counters for diagnostics.
        for (auto& value : frame_.values) value.resize(0);
        throw;
    }
}

void ExecutionContext::compute_forward() {
    for (auto i : plan_.selected_->order) {
        if (frame_.values[i].size() != 0) {
            ++frame_.diagnostics.cache_hits;
            continue;
        }
        const auto& n = plan_.graph_->nodes[i];
        frame_.values[i] = at_node(i, [&]() -> Vector {
            switch (n.kind) {
                case Kind::Variable: return frame_.x.segment(n.offset, n.size);
                case Kind::Constant: return n.constant;
                case Kind::Parameter: {
                    const auto& value = frame_.parameters.at(n.name);
                    check_vector(value, n.size, "graph parameter");
                    return value;
                }
                case Kind::Apply:
                    ++frame_.diagnostics.forward_calls[i];
                    return n.op->forward(pack(frame_.values, n.parents, n.op->input_size()), frame_.parameters);
            }
            throw std::logic_error("unknown node kind");
        });
    }
}

Vector ExecutionContext::forward() {
    ensure_forward();
    return pack(frame_.values, plan_.selected_->outputs, plan_.output_size());
}

Vector ExecutionContext::jvp(const Vector& v) {
    check_vector(v, plan_.input_size(), "graph JVP direction");
    if (auto i = plan_.selected_->missing_jvp)
        throw UnsupportedCapability(label(*i) + " has no JVP on the requested output path");
    ensure_forward();
    const auto& g = *plan_.graph_;
    std::vector<Vector> dots(g.nodes.size());
    for (auto i : plan_.selected_->order) {
        const auto& n = g.nodes[i];
        if (!g.active[i]) dots[i] = Vector::Zero(n.size);
        else if (n.kind == Kind::Variable) dots[i] = v.segment(n.offset, n.size);
        else {
            ++frame_.diagnostics.jvp_calls[i];
            dots[i] = at_node(i, [&] {
                return n.op->jvp(pack(frame_.values, n.parents, n.op->input_size()), frame_.parameters,
                                 pack(dots, n.parents, n.op->input_size()));
            });
        }
    }
    return pack(dots, plan_.selected_->outputs, plan_.output_size());
}

Vector ExecutionContext::vjp(const Vector& w) {
    check_vector(w, plan_.output_size(), "graph VJP weights");
    const auto& s = *plan_.selected_;
    if (s.missing_vjp)
        throw UnsupportedCapability(label(*s.missing_vjp) + " has no VJP on the requested output path");
    ensure_forward();
    const auto& g = *plan_.graph_;
    std::vector<Vector> bars(g.nodes.size());
    for (auto i : s.order)
        if (g.active[i]) bars[i] = Vector::Zero(g.nodes[i].size);
    Index offset = 0;
    for (auto id : s.outputs) {
        const auto n = g.nodes[id.index].size;
        if (g.active[id.index]) bars[id.index] += w.segment(offset, n);
        offset += n;
    }
    Vector result = Vector::Zero(g.inputs);
    for (auto it = s.order.rbegin(); it != s.order.rend(); ++it) {
        const auto i = *it;
        if (!g.active[i]) continue;
        const auto& node = g.nodes[i];
        if (!bars[i].allFinite()) throw NonFiniteResult(label(i) + ": cotangent accumulation overflow");
        if (node.kind == Kind::Variable) {
            result.segment(node.offset, node.size) = bars[i];
            continue;
        }
        ++frame_.diagnostics.vjp_calls[i];
        const Vector incoming = at_node(i, [&] {
            return node.op->vjp(pack(frame_.values, node.parents, node.op->input_size()), frame_.parameters, bars[i]);
        });
        offset = 0;
        for (auto parent : node.parents) {
            const Index n = g.nodes[parent.index].size;
            if (g.active[parent.index]) bars[parent.index] += incoming.segment(offset, n);
            offset += n;
        }
    }
    return result;
}

Vector GraphCache::evaluate(const GraphPlan& plan, const Vector& x, const ParameterView& p,
                            Pass pass, const Vector* seed) {
    std::optional<ExecutionContext::Frame> reusable;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (last_ && !last_->graph.owner_before(plan.graph_) && !plan.graph_.owner_before(last_->graph) &&
            last_->frame.parameters.same_snapshot(p) &&
            last_->frame.x.size() == x.size() &&
            std::memcmp(last_->frame.x.data(), x.data(), sizeof(double) * static_cast<std::size_t>(x.size())) == 0) {
            reusable.emplace(std::move(last_->frame));
            last_.reset();
        }
    }
    ExecutionContext ctx = reusable ? ExecutionContext(plan, std::move(*reusable)) : ExecutionContext(plan, x, p);
    Vector result;
    switch (pass) {
        case Pass::Forward: result = ctx.forward(); break;
        case Pass::Jvp: result = ctx.jvp(*seed); break;
        case Pass::Vjp: result = ctx.vjp(*seed); break;
    }
    // A graph may itself contain an adapter using this cache. Keep only its weak identity.
    std::optional<Entry> entry{Entry{plan.graph_, std::move(ctx.frame_)}};
    {
        std::lock_guard<std::mutex> lock(mutex_);
        last_.swap(entry);
    }
    return result;
}

GraphOperator::GraphOperator(GraphPlan plan, std::shared_ptr<GraphCache> cache)
    : Operator(plan.input_size(), plan.output_size()), plan_(std::move(plan)), cache_(std::move(cache)) {}
OperatorCapabilities GraphOperator::capabilities() const noexcept { return plan_.capabilities(); }
Vector GraphOperator::do_forward(const Vector& x, const ParameterView& p) const {
    if (cache_) return cache_->evaluate(plan_, x, p, GraphCache::Pass::Forward, nullptr);
    return ExecutionContext(plan_, x, p).forward();
}
Vector GraphOperator::do_jvp(const Vector& x, const ParameterView& p, const Vector& v) const {
    if (cache_) return cache_->evaluate(plan_, x, p, GraphCache::Pass::Jvp, &v);
    return ExecutionContext(plan_, x, p).jvp(v);
}
Vector GraphOperator::do_vjp(const Vector& x, const ParameterView& p, const Vector& w) const {
    if (cache_) return cache_->evaluate(plan_, x, p, GraphCache::Pass::Vjp, &w);
    return ExecutionContext(plan_, x, p).vjp(w);
}

GraphObjective::GraphObjective(GraphPlan plan, std::shared_ptr<GraphCache> cache)
    : Objective(plan.input_size()), model_(std::move(plan), std::move(cache)) {
    if (model_.output_size() != 1) throw DimensionError("graph objective requires exactly one scalar output");
}
bool GraphObjective::supports_gradient() const noexcept { return model_.capabilities().vjp; }
double GraphObjective::do_evaluate(const Vector& x, const ParameterView& p) const { return model_.forward(x, p)[0]; }
Vector GraphObjective::do_gradient(const Vector& x, const ParameterView& p) const {
    return model_.vjp(x, p, Vector::Ones(1));
}

Constraint make_constraint(GraphPlan plan, Bounds bounds, std::shared_ptr<GraphCache> cache) {
    return Constraint(std::make_shared<GraphOperator>(std::move(plan), std::move(cache)), std::move(bounds));
}
}  // namespace physopt::graph
