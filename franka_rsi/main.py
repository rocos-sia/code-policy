"""Franka-GPT unified CLI entry point supporting P1 Real2Sim, P2 Evolution, P3 Deploy, and P4 Replay-RSI.

Supports BOTH LLM backends seamlessly:
  --backend openai   -> OpenAIAPIBackend (OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL)
  --backend codex    -> CodexCLIBackend  (local `codex exec` CLI)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from franka_rsi.adapters.perception_adapter import scene_graph_from_npz
from franka_rsi.agent.evolution_loop import SelfEvolutionEngine
from franka_rsi.agent.llm_client import create_llm_backend
from franka_rsi.core.types import SceneGraph
from franka_rsi.evolution.discrepancy_gate import diagnose_and_calibrate_episode
from franka_rsi.evolution.episode_manager import deploy_with_dual_gate
from franka_rsi.evolution.version_manager import SkillRegistry
from franka_rsi.real2sim.scene_builder import build_mujoco_scene


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="franka-gpt", description="Franka-GPT Self-Evolving Manipulation CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_r2s = sub.add_parser("real2sim", help="Build MuJoCo scene directory from an RGB-D .npz frame")
    p_r2s.add_argument("--npz", required=True, help="Input RGB-D .npz file")
    p_r2s.add_argument("--out", required=True, help="Output scene directory")
    p_r2s.add_argument("--scene-id", default="scene_0001")

    p_evo = sub.add_parser("evolve", help="Run skill retrieval & multi-branch evolution on a scene_graph.json")
    p_evo.add_argument("--scene-graph", required=True, help="Path to scene_graph.json")
    p_evo.add_argument("--target", required=True, help="Target object ID in scene_graph.json")
    p_evo.add_argument("--task", required=True, help="Natural language task description")
    p_evo.add_argument("--backend", default="openai", choices=["openai", "codex"])
    p_evo.add_argument("--model", default=None)
    p_evo.add_argument("--reasoning-effort", default=None, choices=["low", "medium", "high", "xhigh"], help="Codex CLI only")
    p_evo.add_argument("--fast", action="store_true", help="Codex CLI only: enable service_tier=fast")
    p_evo.add_argument("--max-rounds", type=int, default=5)
    p_evo.add_argument("--branches", type=int, default=2)

    p_dep = sub.add_parser("deploy", help="Run dual-gate deployment (MuJoCo + Shadow/Real) & record episode")
    p_dep.add_argument("--scene-graph", required=True)
    p_dep.add_argument("--skill", required=True, help="Registered skill name in skill_library")
    p_dep.add_argument("--target", required=True)
    p_dep.add_argument("--episode-out", required=True)
    p_dep.add_argument("--cell", default=None, help="Validated workstation cell JSON (required when --real is set)")
    p_dep.add_argument("--real", action="store_true", help="Execute on real Franka FCI (default: shadow dry-run)")

    p_rep = sub.add_parser("replay-evolve", help="Replay a failed episode in MuJoCo, diagnose/calibrate, and evolve")
    p_rep.add_argument("--episode", required=True, help="Path to failed episode directory")
    p_rep.add_argument("--task", default="Recover from real execution failure and lift target safely")
    p_rep.add_argument("--backend", default="openai", choices=["openai", "codex"])
    p_rep.add_argument("--model", default=None)
    p_rep.add_argument("--reasoning-effort", default=None, choices=["low", "medium", "high", "xhigh"], help="Codex CLI only")
    p_rep.add_argument("--fast", action="store_true", help="Codex CLI only: enable service_tier=fast")
    p_rep.add_argument("--max-rounds", type=int, default=5)

    peg = sub.add_parser("peg-in-hole-bench", help="Run the Panda insertion learning benchmark")
    peg.add_argument("--output-dir", type=Path, default=Path("logs/peg-in-hole-bench"))

    p_pick = sub.add_parser("pick-parcel-rsi", help="Evaluate and improve a reactive conveyor policy in MuJoCo")
    p_pick.add_argument("--backend", choices=["mock", "openai", "codex"], default="mock")
    p_pick.add_argument("--model")
    p_pick.add_argument("--output-dir", type=Path, default=Path("logs/pick-parcel-rsi"))
    p_pick.add_argument("--brain-latency-s", type=float, default=2.0)
    p_pick.add_argument("--decision-latency-s", type=float, default=0.01)
    p_pick.add_argument("--belt-speed-m-s", type=float, default=0.022)
    p_pick.add_argument("--budget-s", type=float, default=12.0, help="Simulation seconds per trial")
    p_pick.add_argument("--real-clock", action="store_true", help="Pace physics with the monotonic wall clock")

    discovery = sub.add_parser("exp1-discovery", help="Compare training feedback in isolated MuJoCo trials")
    discovery.add_argument("--groups", default="A,B,C", help="Comma-separated subset of A,B,C")
    discovery.add_argument("--backend", choices=["codex", "mock"], default="mock")
    discovery.add_argument("--model", default="gpt-6.3-astra")
    discovery.add_argument("--reasoning-effort", default="high")
    discovery.add_argument("--fast", action="store_true")
    discovery.add_argument("--max-rounds", type=int, default=5)
    discovery.add_argument("--output-dir", type=Path, default=Path("logs/exp1-discovery"))

    meta = sub.add_parser("exp34-meta-rsi", help="Run autonomous tool selection or a frozen improver comparison")
    meta.add_argument("--experiment", type=int, choices=(3, 4), default=4)
    meta.add_argument("--backend", choices=("mock", "codex"), default="mock")
    meta.add_argument("--model", default="gpt-6.3-astra")
    meta.add_argument("--reasoning-effort", default="high")
    meta.add_argument("--fast", action="store_true", help="Use the fast Codex service tier")
    meta.add_argument("--budget-steps", type=int, default=30_000)
    meta.add_argument("--max-calls", type=int, default=3)
    meta.add_argument("--output-dir", type=Path, default=Path("logs/exp34-meta-rsi"))

    vision = sub.add_parser("vision-rsi", help="Run two waves of force-constrained embodied RSI")
    vision.add_argument("--backend", choices=("mock", "codex"), default="mock")
    vision.add_argument("--model", default="gpt-6.3-astra")
    vision.add_argument("--reasoning-effort", default="high")
    vision.add_argument("--fast", action="store_true", help="Use the fast Codex service tier")
    vision.add_argument("--budget-steps", type=int, default=30_000)
    vision.add_argument("--max-calls", type=int, default=3)
    vision.add_argument("--safe-force-n", type=float, default=18.0)
    vision.add_argument("--output-dir", type=Path, default=Path("logs/vision-rsi"))

    course = sub.add_parser("l5-curriculum-check", help="Audit frozen Panda policies and screen a MuJoCo course")
    course.add_argument("--output-dir", type=Path, default=Path("logs/l5-curriculum/check"))

    evolve = sub.add_parser("l5-evolve", help="Evolve frozen U2 on internal curricula before one blind audit")
    evolve.add_argument("--backend", choices=("mock", "codex"), default="mock")
    evolve.add_argument("--model", default="gpt-6.3-astra")
    evolve.add_argument("--reasoning-effort", default="high")
    evolve.add_argument("--fast", action="store_true")
    evolve.add_argument("--waves", type=int, default=3)
    evolve.add_argument("--max-attempts", type=int, default=3)
    evolve.add_argument("--budget-steps", type=int, default=30_000)
    evolve.add_argument("--max-calls", type=int, default=3)
    evolve.add_argument("--output-dir", type=Path, default=Path("logs/l5-open-ended"))

    p_web = sub.add_parser("web", help="Launch Franka-GPT Visual Web Studio (live camera + thinking stream + NL console)")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8765)
    p_web.add_argument("--preset", default="tabletop_mixed", choices=["tabletop_mixed", "wall_blocked", "slippery_heavy"])
    p_web.add_argument("--realsense-serial", default=None, help="Optional Intel RealSense D435 serial number")
    p_web.add_argument("--extrinsic", default=None, help="Path to calibrated 4x4 T_base_cam.txt/.npy extrinsic matrix")
    p_web.add_argument("--table-z", type=float, default=0.0, help="Table height in panda_link0 base frame (meters)")
    p_web.add_argument("--no-auto-realsense", action="store_true", help="Do not auto-open USB RealSense D435 at startup")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "l5-evolve":
        from franka_rsi.rsi.l5_evolution import OpenEndedEvolutionRunner

        runner = OpenEndedEvolutionRunner(**{k: v for k, v in vars(args).items() if k != "cmd"})
        report = runner.run()
        print(json.dumps(dict(report=str(runner.output / "report.json"),
                              promoted=[w["promoted"] for w in report["waves"]],
                              gains=report["recursive_gains"], failures=report["failure_counts"])))
        return 0

    if args.cmd == "l5-curriculum-check":
        from franka_rsi.rsi.curriculum import run_curriculum_check

        result = run_curriculum_check(args.output_dir)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return int(not result["accepted"])

    if args.cmd == "vision-rsi":
        from franka_rsi.rsi.vision_rsi_loop import run_vision_rsi

        report = run_vision_rsi(**{key: value for key, value in vars(args).items() if key != "cmd"})
        print(json.dumps({"report": str(args.output_dir / "report.json"),
                          "promoted": [entry["promoted"] for entry in report["lineage"]],
                          "gains_pp": report.get("meta_test", {}).get("gains_pp")}))
        return int("meta_test" not in report)

    if args.cmd == "exp34-meta-rsi":
        from franka_rsi.rsi.meta_rsi import run_exp34

        report = run_exp34(**{key: value for key, value in vars(args).items() if key != "cmd"})
        print(json.dumps({"report": str(args.output_dir / "report.json"),
                          "promoted": report.get("gate", {}).get("passed"),
                          "R_pp": report.get("meta_test", {}).get("R_pp")}))
        return int(not report.get("gate", {}).get("passed", True))

    if args.cmd == "peg-in-hole-bench":
        from franka_rsi.rsi.peg_in_hole_tools import run_benchmark

        report = run_benchmark(args.output_dir)
        print(json.dumps({"report": str(args.output_dir / "report.json"),
                          "evaluations": report["evaluations"], "probe": report["probe"]}))
        return 0

    if args.cmd == "exp1-discovery":
        from franka_rsi.rsi.exp1_discovery import Exp1Runner, IsolatedCodexProposer, MockProposer

        proposer = (
            IsolatedCodexProposer(model=args.model, reasoning_effort=args.reasoning_effort, fast=args.fast)
            if args.backend == "codex" else MockProposer()
        )
        try:
            runner = Exp1Runner(proposer, groups=args.groups, max_rounds=args.max_rounds)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        report = runner.run(args.output_dir)
        summary = {
            group: {key: arm[key] for key in ("first_success_round", "candidate_count", "best_round")}
            for group, arm in report["groups"].items()
        }
        print(json.dumps({"groups": summary, "report": str(args.output_dir / "report.json")}))
        return int(any(not any(r["valid"] for r in arm["rounds"]) for arm in report["groups"].values()))

    if args.cmd == "pick-parcel-rsi":
        from franka_rsi.cerebellum.cross_timing_rsi import CerebellumEvolutionEngine, Experiment

        experiment = Experiment(
            belt_speed_m_s=args.belt_speed_m_s, brain_latency_s=args.brain_latency_s,
            decision_latency_s=args.decision_latency_s, budget_s=args.budget_s, virtual=not args.real_clock,
        )
        engine = CerebellumEvolutionEngine(args.backend, model=args.model, experiment=experiment)
        report = engine.run(args.output_dir)
        print(json.dumps({"accepted": report["accepted"], "cause": report["diagnosis"]["cause"],
                          "report": str(args.output_dir / "report.json")}))
        return 0 if report["accepted"] else 1

    if args.cmd == "real2sim":
        sg, _raw = scene_graph_from_npz(args.npz, scene_id=args.scene_id)
        built = build_mujoco_scene(sg, args.out)
        print(json.dumps({"world_xml": str(built.world_xml), "objects": built.object_ids}, indent=2))
        return 0

    if args.cmd == "evolve":
        sg = SceneGraph.from_dict(json.loads(Path(args.scene_graph).read_text(encoding="utf-8")))
        registry = SkillRegistry()
        kw = {}
        if args.model:
            kw["model"] = args.model
        if args.backend == "codex":
            if args.reasoning_effort:
                kw["reasoning_effort"] = args.reasoning_effort
            kw["fast_mode"] = bool(args.fast)
        llm = create_llm_backend(args.backend, **kw)
        engine = SelfEvolutionEngine(registry, llm, max_rounds=args.max_rounds, n_branches=args.branches)
        res = engine.run(args.task, sg, args.target)
        print(
            json.dumps(
                {
                    "ok": res.ok,
                    "evolved": res.evolved,
                    "selected_skill": res.selected_skill_name,
                    "status": res.registered_record.status if res.registered_record else None,
                    "regression": res.regression_report.decision if res.regression_report else None,
                    "version": res.selected_version,
                    "rounds_used": res.rounds_used,
                    "best_eval": res.best_candidate.eval_report.summary_dict() if res.best_candidate else None,
                },
                indent=2,
            )
        )
        return 0 if res.ok else 1

    if args.cmd == "deploy":
        sg = SceneGraph.from_dict(json.loads(Path(args.scene_graph).read_text(encoding="utf-8")))
        registry = SkillRegistry()
        sk = registry.get_skill(args.skill)
        if sk is None:
            raise SystemExit(f"Skill not found: {args.skill!r}")
        if sk.preconditions.get("specialized_for", sg.scene_id) != sg.scene_id:
            raise SystemExit("Skill is specialized for another scene")
        from franka_rsi.sim.evaluator import infer_task_spec

        dep_kw = dict(
            task_spec=infer_task_spec(sk.preconditions.get("task_type", sk.skill_name)),
            skill_name=sk.skill_name,
            skill_version=sk.version,
            shadow=not args.real,
            no_robot=not args.real,
        )
        if args.cell:
            dep_kw["cell_path"] = args.cell
        rep = deploy_with_dual_gate(
            sk.read_code(),
            sg,
            args.target,
            args.episode_out,
            **dep_kw,
        )
        print(
            json.dumps(
                {
                    "ok": rep.ok,
                    "execution_mode": rep.execution_mode,
                    "gate_failed": rep.gate_failed,
                    "episode_dir": None if rep.episode_dir is None else str(rep.episode_dir),
                },
                indent=2,
            )
        )
        return 0 if rep.ok else 1

    if args.cmd == "replay-evolve":
        diag = diagnose_and_calibrate_episode(args.episode)
        print(json.dumps({"diagnosis": diag.diagnosis, "notes": diag.notes, "calibrated_params": diag.calibrated_params}, indent=2))
        if (
            diag.calibrated_scene is None
            or diag.diagnosis in ("real_succeeded", "unresolved_model_error", "invalid_episode", "invalid_shadow_episode")
            or diag.allow_evolution is not True
        ):
            return 0 if diag.diagnosis == "real_succeeded" else 1
        registry = SkillRegistry()
        kw = {}
        if args.model:
            kw["model"] = args.model
        if args.backend == "codex":
            if args.reasoning_effort:
                kw["reasoning_effort"] = args.reasoning_effort
            kw["fast_mode"] = bool(args.fast)
        llm = create_llm_backend(args.backend, **kw)
        engine = SelfEvolutionEngine(registry, llm, max_rounds=args.max_rounds)
        res = engine.run(args.task, diag.calibrated_scene, diag.nominal_replay.target_id)
        print(json.dumps({"evolved_ok": res.ok, "skill": res.selected_skill_name, "version": res.selected_version}, indent=2))
        return 0 if res.ok else 1

    if args.cmd == "web":
        from franka_rsi.web.server import start_web_server

        start_web_server(
            host=args.host,
            port=args.port,
            preset=args.preset,
            realsense_serial=args.realsense_serial,
            extrinsic_path=args.extrinsic,
            table_z_in_base=args.table_z,
            auto_connect_realsense=not args.no_auto_realsense,
            blocking=True,
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
