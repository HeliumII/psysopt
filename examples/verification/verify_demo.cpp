#include "convolution_problem.hpp"
#include "trajectory.hpp"
#include "physopt/verification/operator_verifier.hpp"
#include "physopt/verification/problem_verifier.hpp"
#include "physopt/verification/report_writer.hpp"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace physopt;
using namespace physopt::verification;

struct Arguments {
    std::string which = "convolution";
    std::filesystem::path output = "verification-reports";
    std::uint64_t seed = 42;
};

Arguments arguments(int argc, char** argv) {
    Arguments a;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (i + 1 == argc)
            throw std::invalid_argument("missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--case")
            a.which = value;
        else if (key == "--output")
            a.output = value;
        else if (key == "--seed") {
            const auto end = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), end, a.seed);
            if (parsed.ec != std::errc{} || parsed.ptr != end)
                throw std::invalid_argument("invalid unsigned seed");
        } else
            throw std::invalid_argument("unknown option " + key);
    }
    return a;
}

std::vector<VerificationReport> run(const Arguments& a) {
    VerificationOptions o;
    o.settings.seed = a.seed;
    o.settings.value_limit = 8; // synthetic demonstration data
    if (a.which == "convolution") {
        auto kernel = std::make_shared<ConvolutionOperator>(4, Eigen::Vector4d(0.5, 1, -0.25, 0.75));
        auto p = example::make_convolution_problem(kernel);
        const Vector x = p.initial();
        o.model_id = "convolution-operator";
        o.sample_id = "convolution-initial";
        o.forward_reference = Eigen::Vector4d(0.8125, 1, 0.5625, 0.46875);
        auto spatial = verify_operator(*kernel, x, p.parameters().snapshot(), o);
        o.model_id = "convolution-problem";
        o.forward_reference = Vector::Constant(1, 0.56494140625);
        o.gradient_reference = Eigen::Vector4d(0.296875, 0.234375, 1.3359375, -0.1796875);
        return {std::move(spatial), verify_problem(p, x, o)};
    }
    if (a.which == "trajectory") {
        o.model_id = "trajectory";
        o.directions = {Eigen::Vector2d(1, -1)};
        o.weights = {Eigen::Vector2d(2, 3)};
        o.forward_reference = Eigen::Vector2d(1.5, 4.75);
        o.settings.random_directions = 0;
        o.settings.random_weights = 0;
        return {verify_operator(example::TrajectoryOperator(2), Eigen::Vector2d(1, 2), {}, o)};
    }
    if (a.which == "large-convolution") {
        constexpr Index n = 4096;
        o.model_id = "large-convolution";
        o.settings.random_directions = 2;
        o.settings.random_weights = 2;
        o.settings.global_budget = {40, 0, 2, 4};
        ConvolutionOperator op(n, Eigen::Vector2d(2, -1));
        return {verify_operator(op, Vector::LinSpaced(n, -0.5, 1), {}, o)};
    }
    if (a.which == "faulty") {
        // Negative control local to this demo. Both derivatives have the wrong magnitude.
        auto doubled = [](const Vector&, const ParameterView&, const Vector& d) -> Vector { return 2 * d; };
        CallbackOperator wrong(
            2, 2, [](const Vector& x, const ParameterView&) { return x; }, doubled, doubled);
        o.model_id = "faulty-operator";
        return {verify_operator(wrong, Eigen::Vector2d(1, 2), {}, o)};
    }
    throw std::invalid_argument("unknown case " + a.which);
}

void save(const VerificationReport& r, const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    for (const std::string ext : {"md", "csv"}) {
        const auto path = dir / (r.model_id + "." + ext);
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(path);
        if (ext == "md")
            write_markdown(r, out);
        else
            write_csv(r, out);
        out.close();
    }
}

void print(const VerificationReport& r) {
    std::cout << r.model_id << " " << name(r.summary()) << "\n";
    std::set<std::pair<std::string, Check>> printed;
    for (const auto& c : r.checks) {
        const bool first = printed.emplace(c.component, c.kind).second;
        if (!first && c.decision.status != Status::Fail && c.decision.status != Status::Error)
            continue;
        std::cout << "  " << c.component << "." << name(c.kind) << " " << name(c.decision.status) << " "
                  << name(c.decision.reason);
        if (c.comparison)
            std::cout << " abs_error=" << c.comparison->absolute;
        std::cout << "\n";
        if (first)
            for (const auto& e : c.steps) {
                std::cout << "    " << e.method << " h=" << e.h << " " << name(e.decision.status);
                if (e.comparison)
                    std::cout << " abs_error=" << e.comparison->absolute;
                std::cout << "\n";
            }
    }
    for (const auto& kv : r.violations)
        std::cout << "  " << kv.first << " max_violation=" << kv.second.maximum << "\n";
    std::cout << "  calls (forward gradient jvp vjp)";
    for (auto n : r.calls.attempted)
        std::cout << " " << n;
    std::cout << " elapsed_seconds=" << r.elapsed_seconds << "\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto a = arguments(argc, argv);
        bool pass = true;
        for (const auto& r : run(a)) {
            print(r);
            save(r, a.output);
            pass &= r.summary() == Status::Pass;
        }
        return pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << e.what()
                  << "\nUsage: physopt_verify_demo --case convolution|trajectory|large-convolution|faulty "
                     "--seed 42 --output DIRECTORY\n";
        return 2;
    }
}
