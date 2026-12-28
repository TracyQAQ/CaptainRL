"""predict_one.py — 单条推理快速调试脚本（与 cmd_predict 同口径，无需 --output）。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["HF_HUB_OFFLINE"] = "1"

from trainer.inference.backend import LayaBackend
from trainer.main import build_parser, scalar_overrides
from trainer.policy.base import load_policy
from trainer.utils import load_config


def _parse_args() -> tuple[argparse.Namespace, argparse.Namespace]:
    """拆出单条调试参数，复用 main.py 的标量默认值，但不强依赖 --output。"""
    dbg = argparse.ArgumentParser(add_help=False)
    dbg.add_argument("--config", default="configs/credit_card_intent.yaml")
    dbg.add_argument("--base-model", default=r"D:/PycharmProjects/laya-train/laya-multilingual")
    dbg.add_argument("--model-dir", default="trained_models/credit_card_intent-v1")
    dbg.add_argument("--device", default=None, choices=["cpu", "mps", "cuda", "auto"])
    dbg.add_argument("--threads", type=int, default=None)
    dbg.add_argument("--text", default=None, help="不传则进入交互式输入")
    dbg.add_argument("--no-warmup", action="store_true", help="跳过预热")
    dbg_args, rest = dbg.parse_known_args()

    cli_argv = [
        "predict",
        "--config", dbg_args.config,
        "--base-model", dbg_args.base_model,
        "--model-dir", dbg_args.model_dir,
        "--output", "__unused__",
    ]
    if dbg_args.device is not None:
        cli_argv.extend(["--device", dbg_args.device])
    if dbg_args.threads is not None:
        cli_argv.extend(["--threads", str(dbg_args.threads)])
    cli_argv.extend(rest)

    main_args = build_parser().parse_args(cli_argv)
    return dbg_args, main_args


def _print_inference_result(
    text: str,
    raw: dict | None,
    ms: float | None,
    error: str | None,
    decision: dict,
) -> None:
    """在原有完整打印之后，追加一份结构化推理结果。"""
    print("\n推理结果：")
    print(f"  输入文本: {text}")
    if error is not None:
        print(f"  推理状态: 失败 ({error})")
    else:
        usage = (raw or {}).get("usage") or {}
        print(
            f"  耗时: {ms:.1f} ms | "
            f"tokens: {usage.get('input_tokens')} | "
            f"truncated: {usage.get('truncated')}"
        )
        answers = (raw or {}).get("answers") or {}
        for q_name, ans in answers.items():
            if not isinstance(ans, dict):
                continue
            probs = ans.get("probabilities") or {}
            probs_str = ", ".join(
                f"{k}={v:.4f}" for k, v in sorted(probs.items(), key=lambda x: x[1], reverse=True)
            )
            print(
                f"  [{q_name}] choice={ans.get('choice')} | "
                f"answer_confidence={ans.get('answer_confidence')} | "
                f"confidence={ans.get('confidence')} | "
                f"probabilities=({probs_str})"
            )

    print(
        f"  [decision] action={decision.get('action')} | "
        f"queue={decision.get('queue')} ({decision.get('queue_name')}) | "
        f"priority={decision.get('priority')} | "
        f"reasons={decision.get('reasons')}"
    )


def main() -> int:
    dbg_args, main_args = _parse_args()
    model_dir = Path(dbg_args.model_dir)
    cfg = load_config(main_args.config, scalar_overrides(main_args))

    # 1) 加载前做一致性检查：checkpoint 是哪个任务、训练口径是什么
    manifest_path = model_dir / "run_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        snap = manifest.get("config_snapshot") or {}
        task = manifest.get("task") or snap.get("name")
        if task and task != cfg.name:
            raise SystemExit(f"checkpoint 任务 {task!r} 与配置 {cfg.name!r} 不一致")

    rl_cfg_path = model_dir / "rl_agent_config.json"
    if rl_cfg_path.is_file():
        rl_cfg = json.loads(rl_cfg_path.read_text(encoding="utf-8"))
        for key in ("max_len", "head_max_len"):
            if key in rl_cfg and rl_cfg.get(key) != getattr(cfg.model, key):
                raise SystemExit(
                    f"{key} 与训练时不一致：checkpoint={rl_cfg.get(key)} config={getattr(cfg.model, key)}"
                )

    backend = LayaBackend(
        cfg,
        checkpoint=model_dir,
        device=cfg.model.device,
        threads=cfg.model.threads,
    )
    print(f"模型就绪：{backend.device}，耗时 {backend.load_seconds:.1f}s")

    # 2) 打印生效阈值——排查“结果和预期不符”的第一站
    policy = load_policy(cfg)
    print("生效策略配置：", json.dumps(cfg.policy, ensure_ascii=False))

    # 3) 预热一次（与 cmd_predict 一致），否则首条耗时含 CUDA 初始化
    if not dbg_args.no_warmup:
        backend.predict("预热")

    text = dbg_args.text if dbg_args.text is not None else input("请输入用户消息：")
    raw, ms, error = None, None, None
    try:
        raw, ms = backend.predict(text)
        json.dumps(raw, allow_nan=False)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    # 保留你原本的打印格式
    if error is None:
        print(f"\n模型输出（{ms:.1f}ms）：")
        print(json.dumps(raw, ensure_ascii=False, indent=2))
    else:
        print(f"\n推理失败：{error}")

    # 4) error 必须传进去，才能复现生产的失败语义
    decision = policy.decide(raw, error=error)
    print("\n策略决策：")
    print(json.dumps(decision, ensure_ascii=False, indent=2))

    # 追加推理结果摘要
    _print_inference_result(text, raw, ms, error, decision)
    return 1 if error else 0


if __name__ == "__main__":
    raise SystemExit(main())