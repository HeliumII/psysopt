from pathlib import Path
import time

import numpy as np
import physopt as po

from .. import _app_kernels, common


class Tracking:
    """The operator returns x1,...,xN; the cost also includes the fixed x0."""
    def __init__(self, op, initial, reference, q, terminal, effort):
        if any(a.shape != initial.shape for a in (reference,q,terminal)):
            raise ValueError("one reference and one weight per state coordinate required")
        if not np.isfinite(np.r_[q,terminal,effort]).all() or min(q.min(),terminal.min(),effort) < 0:
            raise ValueError("tracking weights must be finite and nonnegative")
        self.op, self.initial, self.ref = op, initial, reference
        self.q, self.terminal, self.effort = q, terminal, effort

    def value(self, u, params):
        delta = self.op.forward(u).reshape(u.size,-1) - self.ref
        start = self.initial - self.ref
        return float((start**2)@self.q + np.sum(delta[:-1]**2 * self.q)
                     + (delta[-1]**2)@self.terminal + self.effort*(u@u))

    def gradient(self, u, params):
        delta = self.op.forward(u).reshape(u.size,-1) - self.ref
        cotangent = 2*delta*self.q
        cotangent[-1] = 2*delta[-1]*self.terminal
        return self.op.vjp(u,cotangent.ravel()) + 2*self.effort*u


def plant(s):
    return _app_kernels.CartPole(s["cart_mass"],s["pole_mass"],s["length"],s["gravity"])


def build_problem(s, state, guess):
    op = po.Operator(plant(s).rollout(state,s["horizon"],s["dt"]))
    cost = Tracking(op,state,np.array(s["reference_state"]),np.array(s["Q"]),np.array(s["P"]),s["R"])
    limit = np.full(guess.size,s["force_limit"],dtype=float)
    return po.Problem(guess,cost.value,cost.gradient,(-limit,limit)),cost


def simulate_step(s, state, force, substeps):
    """Independent fine-step simulator solves the two coupled mass equations."""
    mc,mp,l,g = s["cart_mass"],s["pole_mass"],s["length"],s["gravity"]
    def flow(x):
        sn,cs = np.sin(x[1]), np.cos(x[1])
        mass = [[mc+mp,mp*l*cs],[mp*l*cs,mp*l*l]]
        loads = [force+mp*l*sn*x[3]**2, mp*g*l*sn]
        acceleration = np.linalg.solve(mass,loads)
        return np.r_[x[2:],acceleration]

    if substeps < 1:
        raise ValueError("fine simulation requires at least one substep")
    x = np.array(state,dtype=float)
    h = s["dt"]/substeps
    for _ in range(substeps):
        a = flow(x)
        b = flow(x+h*a/2)
        c = flow(x+h*b/2)
        d = flow(x+h*c)
        x += h*(a+2*b+2*c+d)/6
    return x


def closed_loop(s):
    if s["closed_loop_steps"] < 1 or s["substeps"] < 1:
        raise ValueError("closed loop and fine simulation require positive step counts")
    current = np.asarray(s["initial_state"],dtype=float)
    guess = np.zeros(s["horizon"])
    states, free, rows = [current.copy()], [current.copy()], []
    for k in range(s["closed_loop_steps"]):
        start = time.perf_counter()
        p,cost = build_problem(s,current,guess)
        initial_cost = p.value(guess)
        result, metrics = common.solve(p,s)
        row = {"step": k, "time_s": k*s["dt"], "warm_start_objective": initial_cost,
               **metrics, "force_N": None, "coarse_fine_max_abs": None,
               "position_m": float(current[0]), "angle_rad": float(current[1]),
               "speed_m_s": float(current[2]), "angular_speed_rad_s": float(current[3]),
               "step_seconds": None}
        rows.append(row)
        if not result.success:
            row["step_seconds"] = time.perf_counter()-start
            break
        u = result.x
        first = float(u[0])
        prediction = cost.op.forward(u)[:4]
        current = simulate_step(s,current,first,s["substeps"])
        row.update(force_N=first, coarse_fine_max_abs=float(np.max(np.abs(prediction-current))))
        states.append(current.copy())
        guess = np.r_[u[1:], u[-1]]
        row["step_seconds"] = time.perf_counter()-start
        free.append(simulate_step(s,free[-1],0.,s["substeps"]))
    return np.array(states), np.array(free), rows


def run(s, output, plot):
    state = np.asarray(s["initial_state"],dtype=float)
    u0 = np.zeros(s["horizon"])
    p,cost = build_problem(s,state,u0)
    verified = common.verify(cost.op,p,u0,s["seed"],output)
    states,free,rows = closed_loop(s)
    common.write_csv(output / "steps.csv", rows)
    controls = np.array([row["force_N"] for row in rows if row["force_N"] is not None])
    np.savez_compressed(output / "arrays.npz", states=states, zero_input_states=free, controls=controls)
    errors = states - s["reference_state"]
    weight = np.asarray(s["Q"])
    durations = np.array([row["seconds"] for row in rows])
    step_times = np.array([row["step_seconds"] for row in rows])
    failed = [row for row in rows if row["status"] != "Success"]
    applied = [row for row in rows if row["force_N"] is not None]
    feasible = [row["constraint_violation"] for row in rows if row["constraint_violation"] is not None]
    pg = [row["projected_gradient"] for row in rows if row["projected_gradient"] is not None]
    summary = {"verification": verified, "completed_steps": len(controls), "failed_solves": len(failed),
               "initial_state": states[0].tolist(), "final_state": states[-1].tolist(),
               "final_zero_input_state": free[-1].tolist(),
               "initial_state_cost": float(errors[0]**2 @ weight),
               "final_state_cost": float(errors[-1]**2 @ weight),
               "zero_input_final_state_cost": float((free[-1]-s["reference_state"])**2 @ weight),
               "max_abs_force_N": float(np.max(np.abs(controls))) if controls.size else None,
               "max_projected_gradient": max(pg,default=None),
               "max_constraint_violation": max(feasible,default=None),
               "max_coarse_fine_state_difference": max((row["coarse_fine_max_abs"] for row in applied),default=None),
               "solve_ms_p50": float(1000*np.median(durations)),
               "solve_ms_p95": float(1000*np.percentile(durations,95)),
               "step_ms_p50": float(1000*np.median(step_times)),
               "step_ms_p95": float(1000*np.percentile(step_times,95))}
    if failed:
        common.write_json(output / "summary.json",summary)
        raise RuntimeError(f"simulation stopped before applying step {failed[0]['step']}: {failed[0]['status']}")
    if plot:
        render(states,free,controls,s,output / "mpc.png")
    return summary


def render(states,free,u,s,path):
    plt = common.pyplot()
    t = s["dt"]*np.arange(states.shape[0])
    fig,axs = plt.subplots(1,3,figsize=(10.4,3.3),layout="constrained")
    axs[0].plot(t,states[:,0],label="MPC")
    axs[0].plot(t,free[:,0],"--",label="Zero force")
    axs[0].set_ylabel("Cart position (m)")
    axs[1].plot(t,states[:,1],label="MPC")
    axs[1].plot(t,free[:,1],"--",label="Zero force")
    axs[1].set_ylabel("Angle from upright (rad)")
    axs[0].legend()
    axs[2].stairs(u,t)
    for limit in (-s["force_limit"],s["force_limit"]):
        axs[2].axhline(limit,ls=":",color="0.5")
    axs[2].set_ylabel("Applied force (N)")
    for ax in axs:
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=.2)
    fig.suptitle("Closed-loop cart–pole simulation")
    fig.savefig(path,dpi=145)
    plt.close(fig)


def main():
    common.cli("Single-shooting cart-pole MPC", Path(__file__), run)
