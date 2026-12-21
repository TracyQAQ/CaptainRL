"""predict_one.py — 单条推理快速调试脚本（与 cmd_predict 同口径）"""
import os, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["HF_HUB_OFFLINE"] = "1"

from pathlib import Path

from trainer.main import build_parser, scalar_overrides
from trainer.utils import load_config
from trainer.inference.backend import LayaBackend
from trainer.policy.base import load_policy

MODEL_DIR = Path("trained_models/ticket_router-v1")

# 1) 标量只在 main.py 定义一次：复用入口解析器
args = build_parser().parse_args([
    "predict",
    "--config", "configs/ticket_router.yaml",
    "--base-model", r"D:/PycharmProjects/laya-train/laya-multilingual",
    "--model-dir", str(MODEL_DIR),
    "--output", "ticket_output"
])
cfg = load_config(args.config, scalar_overrides(args))

# 2) 加载前做一致性检查：checkpoint 是哪个任务、训练口径是什么
manifest = json.loads((MODEL_DIR / "run_manifest.json").read_text(encoding="utf-8"))
snap = manifest.get("config_snapshot") or {}
task = manifest.get("task") or snap.get("name")
if task != cfg.name:
    raise SystemExit(f"checkpoint 任务 {task!r} 与配置 {cfg.name!r} 不一致")

rl_cfg = json.loads((MODEL_DIR / "rl_agent_config.json").read_text(encoding="utf-8"))
for key in ("max_len", "head_max_len"):
    if rl_cfg.get(key) != getattr(cfg.model, key):
        raise SystemExit(f"{key} 与训练时不一致：checkpoint={rl_cfg.get(key)} config={getattr(cfg.model, key)}")

backend = LayaBackend(cfg, checkpoint=MODEL_DIR)
print(f"模型就绪：{backend.device}，耗时 {backend.load_seconds:.1f}s")

# 3) 打印生效阈值——排查“结果和预期不符”的第一站
policy = load_policy(cfg)
print("生效策略配置：", json.dumps(cfg.policy, ensure_ascii=False))

# 4) 预热一次（与 cmd_predict 一致），否则首条耗时含 CUDA 初始化
backend.predict("预热")

text = input("请输入用户消息：")
raw, ms, error = None, None, None
try:
    raw, ms = backend.predict(text)
    json.dumps(raw, allow_nan=False)
except Exception as exc:
    error = f"{type(exc).__name__}: {exc}"

if error is None:
    print(f"\n模型输出（{ms:.1f}ms）：")
    print(json.dumps(raw, ensure_ascii=False, indent=2))
else:
    print(f"\n推理失败：{error}")

# 5) error 必须传进去，才能复现生产的失败语义
decision = policy.decide(raw, error=error)
print("\n策略决策：")
print(json.dumps(decision, ensure_ascii=False, indent=2))
