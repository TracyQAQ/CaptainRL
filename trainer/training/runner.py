"""训练编排：环境 → 数据读取 → RLCD 进程内训练 → 可复现 run manifest。
"""

from __future__ import annotations

import json
import logging
import os
import platform
import random
from datetime import datetime
from pathlib import Path

from trainer.utils import ProjectConfig, read_dataset
from trainer.training.rlcd import train_rlcd

log = logging.getLogger("trainer")


def setup_env() -> None:
    """必须在首次导入 laya/transformers 之前调用（这些库 import 时固化环境变量）。
    仅保留两道真锁：OMP 崩溃防护 + 联网总开关。"""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ["HF_HUB_OFFLINE"] = "1"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def resolve_base_model(cfg: ProjectConfig) -> str:
    """纯本地模式：base_model 已在配置层校验过，这里只返回绝对路径。"""
    return str(cfg.model.base_model.resolve())


def train(cfg: ProjectConfig, tag: str = "default") -> Path:
    setup_env()

    model_dir = cfg.model_dir(tag)
    if model_dir.exists():
        raise ValueError(f"模型目录已存在：{model_dir}。换 --tag 或删除旧目录。")

    seed_everything(cfg.train.seed)

    rows = read_dataset(cfg.data)

    d = cfg.data
    train_rows = [r for r in rows if r.get(d.split_column) == d.train_split]
    val_rows = [r for r in rows if r.get(d.split_column) == d.val_split]

    if cfg.train.limit:
        train_rows, val_rows = train_rows[: cfg.train.limit], val_rows[: cfg.train.limit]

    log.info("训练 %d 条 / 验证 %d 条", len(train_rows), len(val_rows))

    # 参与训练的题目及各自的带标签样本数
    trained_questions = {
        lm.question: sum(1 for r in train_rows if r.get(lm.column) is not None)
        for lm in cfg.label_maps
    }

    base_dir = resolve_base_model(cfg)
    log.info("纯本地模式，基础模型：%s", base_dir)

    summary = train_rlcd(cfg, base_dir, model_dir, train_rows, val_rows)

    manifest = {
        "task": cfg.name,
        "tag": tag,
        "config_snapshot": cfg.model_dump(mode="json"),
        "row_count": len(rows),
        "trained_questions": trained_questions,
        "base_model": base_dir,
        "train_count": summary["train_items"],
        "calibration_count": summary["calibration_items"],
        "val_count": summary["eval_items"],
        "hyperparameters": cfg.train.model_dump(mode="json"),
        "device": summary["device"],
        "cpu_threads": cfg.model.threads,
        "train_seconds": summary["train_seconds"],
        "epoch_loss": summary["epoch_loss"],
        "val_accuracy_before": summary["val_accuracy_before"],
        "val_accuracy_after": summary["val_accuracy_after"],
        "temperature": summary["temperature"],
        "calibration": summary["calibration"],
        "python": platform.python_version(),
        "platform": platform.platform(),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    (model_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    if summary["val_accuracy_before"] is not None and summary["val_accuracy_after"] is not None:
        log.info("验证集准确率：%.1f%% → %.1f%%",
                 summary["val_accuracy_before"] * 100, summary["val_accuracy_after"] * 100)
    log.info("训练完成，manifest 已写入：%s", model_dir)
    return model_dir
