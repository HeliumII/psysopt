"""Run and record the common verification and box-solve stages."""
import argparse
import csv
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import physopt as po


def config(path, profile):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "common" in data:
        return {**data["common"], **data[profile]}
    return data  # Also accept the resolved config.json saved by a previous run.


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(op, problem, initial, seed, output):
    statuses = {}
    for name, model, required in (("operator", op, ("jvp", "vjp", "adjoint")),
                                  ("objective", problem, ("gradient",))):
        report = po.verify(model, initial, seed=seed, required=required)
        (output / f"verify-{name}.csv").write_text(report.csv(), encoding="utf-8")
        (output / f"verify-{name}.md").write_text(report.markdown(), encoding="utf-8")
        statuses[name] = report.status
    if any(value != "PASS" for value in statuses.values()):
        raise RuntimeError(f"derivative verification {statuses}")
    return statuses


def solve(problem, settings):
    start = time.perf_counter()
    result = po.solve(problem, method="lbfgsb", gradient_tol=settings["gradient_tol"],
                      max_iterations=settings["max_iterations"])
    metrics = {"status": result.status, "message": result.message, "objective": result.fun,
               "iterations": result.iterations, "evaluations": result.evaluations,
               "projected_gradient": result.projected_gradient_norm,
               "constraint_violation": result.constraint_violation,
               "seconds": time.perf_counter() - start}
    return result, metrics


def require_solution(result, output, metrics):
    if not result.success:
        write_json(output / "summary.json", metrics)
        raise RuntimeError(f"{result.status}: {result.message}")


def cli(name, default_config, run, *, profiles=("smoke", "benchmark"), load_config=config):
    parser = argparse.ArgumentParser(description=name)
    parser.add_argument("--profile", choices=profiles, default="smoke")
    parser.add_argument("--config", type=Path, default=Path(default_config).with_name("config.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", action="store_true", help="render a PNG using the plots extra")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # Publish only evidence from this invocation, including partial diagnostics on failure.
    final_summary = args.output / "summary.json"
    write_json(final_summary, {"run_status": "running", "artifacts": []})
    with TemporaryDirectory(dir=args.output) as work:
        stage = Path(work)
        summary = {"run_status": "interrupted"}
        try:
            settings = load_config(args.config, args.profile)
            write_json(stage / "config.json", settings)
            summary = run(settings, stage, args.plot)
            summary["run_status"] = "success"
        except Exception as exc:
            partial = stage / "summary.json"
            summary = json.loads(partial.read_text(encoding="utf-8")) if partial.exists() else {}
            summary.update(run_status="failed", error=str(exc))
            raise
        finally:
            artifacts = sorted(f.name for f in stage.iterdir() if f.name != "summary.json")
            for name in artifacts:
                (stage / name).replace(args.output / name)
            summary["artifacts"] = artifacts
            write_json(final_summary, summary)
    print(json.dumps(summary, allow_nan=False))


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def relative_error(value, reference):
    return float(np.linalg.norm(value-reference) / max(np.linalg.norm(reference), 1e-15))
