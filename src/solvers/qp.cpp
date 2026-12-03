#include "physopt/solvers/sqp.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>

namespace physopt::solvers {

QpStep solve_convex_qp(const Eigen::MatrixXd& h, const Vector& grad, const Eigen::MatrixXd& a,
                      const Vector& r, Index ne, const Vector& seed, double tol) {
    const Index n = grad.size(), m = r.size(), ni = m-ne;
    if (n < 1 || n > 128 || m > 768 || ne < 0 || ni < 0 || h.rows()!=n || h.cols()!=n ||
        a.rows()!=m || a.cols()!=n || seed.size()!=m || !(tol>0) || !std::isfinite(tol) ||
        !h.allFinite() || !grad.allFinite() || !a.allFinite() || !r.allFinite() ||
        !seed.allFinite() || !h.isApprox(h.transpose(),1e-12))
        throw std::invalid_argument("Invalid small convex QP layout, values, or tolerance");
    QpStep out;
    Eigen::LLT<Eigen::MatrixXd> chol(h);
    if (chol.info()!=Eigen::Success) { out.message="QP Hessian is not positive definite"; return out; }
    const auto e=a.topRows(ne), g=a.bottomRows(ni);
    Eigen::MatrixXd y=chol.solve(e.transpose()), p=chol.solve(g.transpose());
    Vector d=chol.solve(-grad);
    Eigen::LDLT<Eigen::MatrixXd> schur;
    if (ne) {
        schur.compute(e*y);
        if (schur.info()!=Eigen::Success || schur.vectorD().minCoeff() <=
                1e-13*std::max(1.0,schur.vectorD().cwiseAbs().maxCoeff())) {
            out.message="Rank-deficient equality Jacobian"; return out;
        }
        d -= y*schur.solve(e*d+r.head(ne));
        p -= y*schur.solve(e*p).eval();
    }
    Vector mu=seed.tail(ni).cwiseMax(0.);
    d -= p*mu;
    Vector diag(ni);
    for (Index j=0;j<ni;++j) diag[j]=g.row(j).dot(p.col(j));
    for (int sweep=0;sweep<1200;++sweep) {
        for (Index j=0;j<ni;++j) {
            const double slack=g.row(j).dot(d)+r[ne+j];
            if (diag[j]<=1e-18) {
                if (slack>tol) { out.message="Inconsistent linearized bounds"; return out; }
                continue;
            }
            const double next=std::max(0.,mu[j]+slack/diag[j]);
            d.noalias() -= (next-mu[j])*p.col(j);
            mu[j]=next;
        }
        Vector residual=a*d+r, v(m);
        v.tail(ni)=mu;
        if (ne) v.head(ne)=schur.solve(r.head(ne)-e*chol.solve(grad+g.transpose()*mu));
        if (!d.allFinite() || !v.allFinite()) break;
        const double eq=ne?residual.head(ne).cwiseAbs().maxCoeff():0.;
        const double ineq=ni?std::max(0.,residual.tail(ni).maxCoeff()):0.;
        const double comp=ni?(residual.tail(ni).array()*mu.array()).abs().maxCoeff():0.;
        const double station=(h*d+grad+a.transpose()*v).lpNorm<Eigen::Infinity>();
        if (std::max({eq,ineq,comp,station})<=tol) {
            out.solved=true; out.step=d; out.multipliers=v; out.message="QP KKT satisfied"; return out;
        }
    }
    out.message="QP residual tolerance not reached within sweep budget";
    return out;
}
} // namespace physopt::solvers
