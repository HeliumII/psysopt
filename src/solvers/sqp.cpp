#include "physopt/solvers/sqp.hpp"
#include "physopt/verification/problem_verifier.hpp"
#include <algorithm>
#include <cmath>

namespace physopt::solvers {
namespace {
using Matrix=Eigen::MatrixXd;
struct BudgetExceeded {};
struct Iterate { double cost; Vector grad, residual; Matrix jac; };
std::vector<ConstraintSide> sides(const Problem& p) {
    auto c=p.constraint_bounds(), x=p.variable_bounds();
    std::vector<ConstraintSide> rows;
    for (bool equality : {true,false}) {
        for (Index i=0;i<c.size()+x.size();++i) {
            const auto& b=i<c.size()?c:x;
            const Index j=i<c.size()?i:i-c.size();
            const double lo=b.lower()[j], hi=b.upper()[j];
            if ((lo==hi)!=equality) continue;
            if (equality) rows.push_back({i,1.,lo,true});
            else {
                if (std::isfinite(lo)) rows.push_back({i,-1.,lo,false});
                if (std::isfinite(hi)) rows.push_back({i,1.,hi,false});
            }
        }
    }
    return rows;
}
double violation(const Vector& r, Index ne, bool sum) {
    double v=0;
    for (Index i=0;i<r.size();++i) {
        const double z=i<ne?std::abs(r[i]):std::max(0.,r[i]);
        v=sum?v+z:std::max(v,z);
    }
    return v;
}
KktResidual check(const Iterate& it, const Vector& v, Index ne) {
    const Index ni=v.size()-ne;
    return {(it.grad+it.jac.transpose()*v).lpNorm<Eigen::Infinity>(),violation(it.residual,ne,false),
            ni?std::max(0.,-v.tail(ni).minCoeff()):0.,
            ni?(v.tail(ni).array()*it.residual.tail(ni).array()).abs().maxCoeff():0.};
}
} // namespace

double KktResidual::maximum() const { return std::max({stationarity,primal,dual,complementarity}); }

SqpResult solve_sqp(const Problem& p,const SqpOptions& o,const SqpWarmStart* warm) {
    SqpResult out;
    const auto snapshot=p.parameters().snapshot();
    out.parameter_version=snapshot.version();
    auto finish=[&](TerminationStatus s,const std::string& reason){out.status=s;out.message=reason;return out;};
    const Index n=p.dimension(), m=p.constraint_size();
    if (n>128 || m>256 || !p.supports_gradient() || (m && !p.supports_constraint_jvp()))
        return finish(TerminationStatus::UnsupportedCapability,"SQP requires analytic products and n<=128, m<=256");
    if (!(o.gradient_tol>0) || !std::isfinite(o.gradient_tol) || o.max_linesearch<1)
        throw std::invalid_argument("Invalid SQP tolerance or line search budget");
    out.layout=sides(p);
    const Index k=static_cast<Index>(out.layout.size());
    const Index ne=std::count_if(out.layout.begin(),out.layout.end(),[](const auto& s){return s.equality;});
    Vector x=o.initial.value_or(p.initial()), v=Vector::Zero(k);
    if (warm) {
        if (warm->owner!=&p || warm->parameter_version!=snapshot.version() || warm->multipliers.size()!=k)
            throw std::invalid_argument("Incompatible SQP warm-start layout or parameter version");
        x=warm->x; v=warm->multipliers;
    }
    if (x.size()!=n || !x.allFinite() || !v.allFinite() || (v.tail(k-ne).array()<0.).any())
        throw std::invalid_argument("Invalid SQP initial point or multipliers");
    auto charge=[&](){if (out.evaluations>=o.max_evaluations) throw BudgetExceeded{}; ++out.evaluations;};
    auto residual=[&](const Vector& point) {
        Vector raw(m+n), r(k);
        if (m) { charge(); raw.head(m)=p.evaluate_constraints(point,snapshot); }
        raw.tail(n)=point;
        for (Index i=0;i<k;++i) { auto side=out.layout[i];r[i]=side.sign*(raw[side.source]-side.bound); }
        return r;
    };
    auto evaluate=[&](const Vector& point) {
        charge(); auto fg=p.value_and_grad(point,snapshot);
        Iterate it{fg.value,std::move(fg.gradient),residual(point),Matrix(k,n)};
        Matrix j(m,n);
        if (m) for (Index i=0;i<n;++i) {charge();j.col(i)=p.evaluate_constraint_jvp(point,Vector::Unit(n,i),snapshot);}
        for (Index i=0;i<k;++i) {
            auto s=out.layout[i];
            if (s.source<m) it.jac.row(i)=s.sign*j.row(s.source);
            else {it.jac.row(i).setZero();it.jac(i,s.source-m)=s.sign;}
        }
        return it;
    };
    try {
        if (o.preflight) {
            auto report=verification::verify_problem(p,x,{});
            if (report.summary()!=verification::Status::Pass || report.parameter_version!=snapshot.version())
                return finish(TerminationStatus::VerificationFailed,"Derivative preflight failed or snapshot changed");
        }
        Matrix h=Matrix::Identity(n,n);
        auto it=evaluate(x);
        out.initial_violation=violation(it.residual,ne,false);
        double penalty=1.;
        for (;;) {
            out.solution=x; out.objective_value=it.cost; out.constraint_violation=violation(it.residual,ne,false);
            if (o.cancelled && o.cancelled()) return finish(TerminationStatus::Cancelled,"Cancellation requested");
            auto qp=solve_convex_qp(h,it.grad,it.jac,it.residual,ne,v,std::max(1e-11,o.gradient_tol*.05));
            if (!qp.solved) return finish(TerminationStatus::NumericalFailure,qp.message);
            v=qp.multipliers; out.multipliers=v; out.kkt=check(it,v,ne);
            if (out.kkt->maximum()<=o.gradient_tol) {
                auto fresh=evaluate(x);
                out.kkt=check(fresh,v,ne);
                if (out.kkt->maximum()<=o.gradient_tol)
                    return finish(TerminationStatus::Success,"Independent final KKT check passed");
                return finish(TerminationStatus::VerificationFailed,"Final KKT reevaluation disagreed");
            }
            if (out.iterations>=o.max_iterations) return finish(TerminationStatus::MaxIterations,"SQP iteration budget reached");
            const double viol=violation(it.residual,ne,true);
            if (k) penalty=std::max(penalty,1.5*v.cwiseAbs().maxCoeff()+1.);
            const double slope=it.grad.dot(qp.step)-penalty*viol;
            double alpha=1.; bool accepted=false;
            Vector next;
            for(int ls=0;ls<o.max_linesearch;++ls,alpha*=.5) {
                next=x+alpha*qp.step;
                charge(); const double f=p.evaluate_objective(next,snapshot);
                if (f+penalty*violation(residual(next),ne,true)<=it.cost+penalty*viol+1e-4*alpha*std::min(0.,slope)) {
                    accepted=true;break;
                }
            }
            if (!accepted) return finish(TerminationStatus::LineSearchFailed,"L1 merit backtracking exhausted");
            auto updated=evaluate(next);
            Vector s=next-x, y=updated.grad-it.grad+(updated.jac-it.jac).transpose()*v, bs=h*s;
            const double shs=s.dot(bs); double sy=s.dot(y);
            if (shs>1e-20 && std::isfinite(sy)) {
                if (sy<.2*shs) {
                    const double theta=.8*shs/(shs-sy);
                    y=theta*y+(1.-theta)*bs; sy=s.dot(y); ++out.damped_updates;
                }
                h.noalias() += y*y.transpose()/sy-bs*bs.transpose()/shs;
                h=(.5*(h+h.transpose())).eval();
            } else ++out.skipped_updates;
            x=next;it=std::move(updated);out.step_lengths.push_back(alpha);++out.iterations;
            out.kkt.reset(); out.multipliers.reset();
        }
    } catch(const BudgetExceeded&) {return finish(TerminationStatus::MaxEvaluations,"Model evaluation budget reached");}
      catch(const std::domain_error& e) {return finish(TerminationStatus::NumericalFailure,e.what());}
}
} // namespace physopt::solvers
