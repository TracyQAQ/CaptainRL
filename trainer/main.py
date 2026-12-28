"""统一命令行入口。在项目根目录 Laya_demo/ 下运行：

    python -m trainer.main train --tag v1 --epochs 8
    python -m trainer.main train --tag v2 --group-size 8 --sigma-end 0.05   # RLCD 超参
    python -m trainer.main predict --model-dir models/ticket_router-v1 --output runs/v1-eval --split holdout

配置分工：全部标量参数（含默认值）在本文件用 argparse 定义，是唯一取值来源；
YAML（--config）只承载结构项：name / questions / label_maps / display_names / data / policy_module / policy。
没有覆盖机制、没有配置层兜底—— utils.py 的容器类只做结构校验，缺值直接报错。
"""

from __future__ import annotations

import os  # 必须先于一切可能引入 torch/numpy(MKL) 的导入：OpenMP 运行时在 DLL 初始化瞬间读取该变量

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["HF_HUB_OFFLINE"] = "1"  # 纯本地总开关，同样提前到入口

import argparse
import json
import logging
import sys
import time

from trainer.utils import load_config, resolve, read_dataset, write_json, write_jsonl

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("trainer")


def scalar_overrides(args) -> dict:
    """命令行标量 → 配置点号路径（TrainSpec/ModelSpec 顶层路径均无默认值，
    因此所有键无条件注入，缺一即校验报错——这就是"全部从 main.py 获取"。"""
    return {
        "model_root": args.model_root,
        "output_root": args.output_root,
        "model.base_model": args.base_model,
        "model.lang": args.lang,
        "model.max_len": args.max_len,
        "model.head_max_len": args.head_max_len,
        "model.device": args.device,
        "model.threads": args.threads,
        "train.epochs": args.epochs,
        "train.batch_size": args.batch_size,
        "train.micro_batch": args.micro_batch,
        "train.seed": args.seed,
        "train.encoder_lr": args.encoder_lr,
        "train.head_lr": args.head_lr,
        "train.limit": args.limit,
        "train.group_size": args.group_size,
        "train.sigma_start": args.sigma_start,
        "train.sigma_end": args.sigma_end,
        "train.w_sphere": args.w_sphere,
        "train.w_rps": args.w_rps,
        "train.weight_decay": args.weight_decay,
        "train.calib_max": args.calib_max,
        "train.calib_chunk": args.calib_chunk,
        "train.seed_calib": args.seed_calib,
        "train.save_every_steps": args.save_every_steps,
        "train.save_total_limit": args.save_total_limit,
    }


# ================================================================
# 子命令实现
# ================================================================

def cmd_train(args) -> int:
    cfg = load_config(args.config, scalar_overrides(args))
    # 基座目录只有训练需要（predict 只依赖 checkpoint）：
    # 存在性检查从 ModelSpec 配置校验层挪到这里，且在 load_config 解析为绝对路径之后执行
    base = cfg.model.base_model
    if not base.is_dir() or not (base / "rl_agent_config.json").is_file():
        raise ValueError(f"base_model 必须是完整的本地 Laya 目录（含 rl_agent_config.json）：{base}")
    from trainer.core.runner import train
    train(cfg, tag=args.tag)
    return 0


def cmd_predict(args) -> int:
    cfg = load_config(args.config, scalar_overrides(args))
    output = resolve(args.output)
    if output.exists():
        raise ValueError(f"输出目录已存在：{output}。请换一个新目录。")
    model_dir = resolve(args.model_dir)
    if not (model_dir / "rl_agent_config.json").exists():
        raise ValueError(f"没有找到微调后的模型：{model_dir}。请先运行 train。")

    from trainer.eval.metrics import evaluate_predictions
    from trainer.inference.backend import LayaBackend
    from trainer.policy.base import load_policy

    print("加载微调后的 Laya 模型（离线模式，只用本地缓存权重）。", flush=True)
    backend = LayaBackend(cfg, device=cfg.model.device, threads=cfg.model.threads, checkpoint=model_dir)
    print(f"模型已加载：{backend.device}，加载耗时 {backend.load_seconds:.2f} 秒。预热中……", flush=True)
    _, warmup_ms = backend.predict("订单 DEMO 的电子发票需要补开。")

    policy = load_policy(cfg)
    d = cfg.data
    rows = read_dataset(cfg.data)
    wanted = {args.split} if args.split else set(d.eval_splits or [d.val_split])
    rows = [r for r in rows if r.get(d.split_column) in wanted]
    if not rows:
        raise ValueError(f"没有命中 split {sorted(wanted)} 的评测工单")

    records, started = [], time.perf_counter()
    for index, row in enumerate(rows, 1):
        log.info("推理 %d/%d [%s]", index, len(rows), row.get(d.id_column))
        raw, ms, error = None, None, None
        try:
            raw, ms = backend.predict(row[d.text_column])
            json.dumps(raw, allow_nan=False)  # NaN 等异常不能进入落盘 JSON
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        records.append({"row": row, "model_output": raw, "predict_ms": ms, "error": error,
                        "decision": policy.decide(raw, error)})

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "entrypoint": "python -m trainer.main predict",
        "task": cfg.name,
        "config_snapshot": cfg.model_dump(mode="json"),
        "split": sorted(wanted),
        "model": backend.metadata(),
        "policy": policy.name,
        "train_manifest": json.loads((model_dir / "run_manifest.json").read_text("utf-8"))
        if (model_dir / "run_manifest.json").exists() else None,
        "warmup_ms": warmup_ms,
        "prediction_loop_seconds": round(time.perf_counter() - started, 3),
    }
    output.mkdir(parents=True, exist_ok=False)
    write_jsonl(output / "records.jsonl", records)
    write_json(output / "manifest.json", manifest)

    summary = evaluate_predictions(cfg, records)
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n已保存：{output}")
    return 1 if any(r["error"] for r in records) else 0


# ================================================================
# 参数定义（标量唯一来源；默认值在此维护，train/predict 参数集一致）
# ================================================================

def _add_common(sp: argparse.ArgumentParser) -> None:
    """train/predict 共用全部标量旗标（RLCD 超参也在内：predict 携带但不消费，
    这样 TrainSpec 的 required 字段在任何子命令下都有值，无需配置层兜底）。"""
    sp.add_argument("--config", default="configs/ticket_router.yaml",
                    help="YAML 配置：name/questions/label_maps/display_names/data/policy_module/policy")
    # ---- 顶层 ----
    sp.add_argument("--model-root", default="trained_models", help="模型保存根目录")
    sp.add_argument("--output-root", default="outputs", help="输出根目录")

    # ---- train ----
    sp.add_argument("--epochs", type=int, default=5, help="训练轮数")
    sp.add_argument("--batch-size", type=int, default=16, help="全局批大小（须为 --micro-batch 整数倍）")
    sp.add_argument("--micro-batch", type=int, default=8, help="单次前向批大小")
    sp.add_argument("--seed", type=int, default=0, help="随机种子")
    sp.add_argument("--encoder-lr", type=float, default=2.5e-5, help="编码器学习率")
    sp.add_argument("--head-lr", type=float, default=1e-4, help="头学习率")
    sp.add_argument("--limit", type=int, default=0, help="只取前 N 条样本（0 = 全量；仅 train 消费）")

    # ---- RLCD 超参 ----
    sp.add_argument("--group-size", type=int, default=4, metavar="N", help="组内噪声探索组大小（≥2）")
    sp.add_argument("--sigma-start", type=float, default=0.4, help="噪声尺度退火起点")
    sp.add_argument("--sigma-end", type=float, default=0.1, help="噪声尺度退火终点")
    sp.add_argument("--w-sphere", type=float, default=0.75, help="球面得分奖励权重")
    sp.add_argument("--w-rps", type=float, default=1.0, help="排名概率奖励权重")
    sp.add_argument("--weight-decay", type=float, default=0.01, help="AdamW 权重衰减")
    sp.add_argument("--calib-max", type=int, default=400, help="温度校准最多用样本数")
    sp.add_argument("--calib-chunk", type=int, default=16, help="校准前向批大小")
    sp.add_argument("--seed-calib", type=int, default=20260922, help="校准集划分种子")

    # ---- 阶段快照 ----
    sp.add_argument("--save-every-steps", type=int, default=0,
                    help="每 N 次参数更新保存一份步级快照；0 = 只在每轮 epoch 末保存")
    sp.add_argument("--save-total-limit", type=int, default=0,
                    help="最多保留的阶段快照份数（按全局步数轮转，旧的先删）")

    # ---- model ----
    sp.add_argument("--base-model", default="D:\\PycharmProjects\\CaptainRL\\base_models\\laya-multilingual",
                    help="本地基础模型目录（含 rl_agent_config.json）")
    sp.add_argument("--lang", default="zh", help="语言")
    sp.add_argument("--max-len", type=int, default=1024, help="主序列最大长度")
    sp.add_argument("--head-max-len", type=int, default=256, help="头序列最大长度")
    sp.add_argument("--device", default="auto", choices=["cpu", "mps", "cuda", "auto"], help="设备")
    sp.add_argument("--threads", type=int, default=4, help="CPU 线程数（train/predict 同源）")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="trainer", description="Laya_demo 通用微调训练框架")
    sub = parser.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("train", help="全量训练，产出模型目录 + run_manifest.json")
    _add_common(sp)
    sp.add_argument("--tag", default="default", help="运行标签：模型保存到 {model-root}/{name}-{tag}")
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("predict", help="用微调模型批量推理，产出 records/manifest/summary")
    _add_common(sp)
    sp.add_argument("--model-dir", required=True, help="微调模型目录（含 rl_agent_config.json）")
    sp.add_argument("--output", required=True, help="新的输出目录；已存在时拒绝覆盖")
    sp.add_argument("--split", default=None, help="只评某个分区；默认评 YAML 的 eval_splits 或 val")
    sp.set_defaults(func=cmd_predict)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return args.func(args)
    except (ValueError, OSError, FileNotFoundError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
