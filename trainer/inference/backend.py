"""推理封装：纯本地模式。必须传入本地 checkpoint 目录，无任何联网加载分支。"""
from __future__ import annotations

import importlib.metadata
import os
import platform
import time
from pathlib import Path
from trainer.utils import ProjectConfig


class LayaBackend:
    def __init__(self, cfg: ProjectConfig, *, checkpoint: Path | str,
                 device: str = "auto", threads: int = 4):
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        os.environ["HF_HUB_OFFLINE"] = "1"

        import torch
        import laya
        torch.set_num_threads(threads)
        torch.manual_seed(0)

        self.cfg = cfg
        self.questions = {name: q.to_model_dict() for name, q in cfg.questions.items()}
        self.checkpoint = str(Path(checkpoint).resolve())
        if not (Path(self.checkpoint) / "rl_agent_config.json").is_file():
            raise ValueError(f"checkpoint 不是完整的本地 Laya 目录：{self.checkpoint}")

        started = time.perf_counter()
        self.agent = laya.load(self.checkpoint, device=None if device == "auto" else device)
        self.load_seconds = round(time.perf_counter() - started, 3)
        self.device = str(self.agent.device)
        self.threads = threads

    def predict(self, text: str):
        import torch

        def sync():
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            elif self.device.startswith("mps"):
                torch.mps.synchronize()

        sync()
        started = time.perf_counter()
        result = self.agent.predict(text, self.questions, lang=self.cfg.model.lang,
                                    max_len=self.cfg.model.max_len,
                                    head_max_len=self.cfg.model.head_max_len)
        sync()
        return result, round((time.perf_counter() - started) * 1000, 2)

    def metadata(self) -> dict:
        return {
            "source": "local_laya_inference",
            "base_model_dir": str(self.cfg.model.base_model.resolve()),
            "checkpoint_path": self.checkpoint,
            "finetuned_checkpoint": Path(self.checkpoint).name,
            "device": self.device, "cpu_threads": self.threads,
            "max_len": self.cfg.model.max_len, "head_max_len": self.cfg.model.head_max_len,
            "load_seconds": self.load_seconds,
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {n: importlib.metadata.version(n)
                         for n in ["laya", "torch", "transformers", "numpy", "huggingface-hub"]},
            "shipped_temperature": self.agent.cfg.get("temperature"),
        }
