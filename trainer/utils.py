"""配置与 IO 层：只承载结构与校验，不携带任何参数默认值。

分工（最终版）：
- YAML（--config）：name / questions / label_maps / display_names / data / policy_module / policy
- main.py（argparse，含默认值）：model_root / output_root / train.* / model.*

load_config 的 overrides 通道把命令行标量注入后统一校验；任一标量缺失直接报错，无兜底。
相对路径（数据、模型、输出目录）在加载时统一按项目根解析。"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

# ================================================================
# 配置层
# ================================================================

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve(path: Path | str) -> Path:
    """相对路径按项目根解析；绝对路径原样返回。"""
    p = Path(path)
    return p if p.is_absolute() else _PROJECT_ROOT / p


class QuestionSpec(BaseModel):
    """一个问题 = 题型 + 题干 + 候选说明。训练与推理共用同一份定义。"""

    model_config = ConfigDict(extra="forbid")

    type: Literal["choice", "noul", "score"]
    instructions: str = Field(min_length=1)
    criteria: dict[str, str] | list[str]
    labels: dict[str, str] | None = None  # 仅 noul 用

    @model_validator(mode="after")
    def _check(self):
        if self.type == "choice" and (not isinstance(self.criteria, dict) or len(self.criteria) < 2):
            raise ValueError("choice 的 criteria 必须是 ≥2 个选项的映射")
        if self.type == "score" and (not isinstance(self.criteria, list) or len(self.criteria) < 2):
            raise ValueError("score 的 criteria 必须是 ≥2 级的列表")
        if self.type == "noul" and self.labels and set(self.labels) != {"false", "true"}:
            raise ValueError("noul 的 labels 只允许 false/true")
        return self

    def value_domain(self) -> list[str]:
        """该问题的全部合法答案。"""
        if self.type == "choice":
            return list(self.criteria.keys())
        if self.type == "noul":
            return ["false", "true"]
        return [str(i) for i in range(len(self.criteria))]

    def to_model_dict(self) -> dict:
        """喂给 laya 的原始格式。"""
        d = {"type": self.type, "instructions": self.instructions, "criteria": self.criteria}
        if self.labels:
            d["labels"] = self.labels
        return d


def normalize_label(raw, q: QuestionSpec) -> str | None:
    """把任意原始标签规范化到问题的答案域；失败返回 None。"""
    if q.type == "choice":
        if raw is None or isinstance(raw, bool):
            return None
        s = str(raw).strip()
        return s if s in q.value_domain() else None
    if q.type == "noul":
        if isinstance(raw, bool):
            return "true" if raw else "false"
        s = str(raw).strip().lower()
        return {"1": "true", "0": "false", "是": "true", "否": "false"}.get(
            s, s if s in ("true", "false") else None)
    if isinstance(raw, bool):
        return None
    try:
        v = int(raw)
    except (TypeError, ValueError):
        return None
    return str(v) if str(v) in q.value_domain() else None


class LabelMap(BaseModel):
    """数据列 → 问题答案。column 缺失或全空的问题自动不参与训练。"""

    model_config = ConfigDict(extra="forbid")

    question: str
    column: str


class DataSpec(BaseModel):
    """数据源（YAML 维护；main.py 不定义 data 旗标）。

    字段默认值仅作为 YAML 缺键时的书写便捷，与命令行无竞争关系。
    """

    model_config = ConfigDict(extra="forbid")

    paths: list[Path] = Field(default_factory=list)
    path: Path | None = None
    format: Literal["jsonl", "csv", "parquet"] = "jsonl"
    id_column: str = "id"
    text_column: str = "text"
    split_column: str | None = "split"
    train_split: str = "train"
    val_split: str = "val"
    eval_splits: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _merge(self):
        if self.path is not None:
            self.paths = [self.path, *self.paths]
        if not self.paths:
            raise ValueError("dataset.path / dataset.paths 至少提供一个数据文件")
        return self


class TrainSpec(BaseModel):
    """训练/RLCD 超参容器：只有结构与校验，无任何默认值。

    全部取值由 main.py 的 argparse（含默认值）在每次运行时注入；
    任一字段缺值在 pydantic 校验阶段直接报错。
    """

    model_config = ConfigDict(extra="forbid")

    epochs: int = Field(ge=1)
    batch_size: int
    micro_batch: int
    seed: int
    encoder_lr: float
    head_lr: float
    limit: int

    # ---- RLCD 超参（值来自 main.py --group-size 等）----
    group_size: int = Field(ge=2)
    sigma_start: float = Field(gt=0)
    sigma_end: float = Field(gt=0)
    w_sphere: float = Field(ge=0)
    w_rps: float = Field(ge=0)
    weight_decay: float = Field(ge=0)
    calib_max: int = Field(ge=0)
    calib_chunk: int = Field(ge=1)
    seed_calib: int

    # ---- 阶段快照（值来自 main.py --save-every-steps / --save-total-limit）----
    save_every_steps: int = Field(ge=0)  # 0 = 关闭步级快照，仅每轮 epoch 末保存
    save_total_limit: int = Field(ge=0)  # 最多保留的阶段快照份数

    @model_validator(mode="after")
    def _check_batch(self):
        if self.batch_size % self.micro_batch:
            raise ValueError("batch_size 必须是 micro_batch 的整数倍")
        return self


class ModelSpec(BaseModel):
    """模型配置容器：无默认值，取值全部来自 main.py 旗标。"""

    model_config = ConfigDict(extra="forbid")

    base_model: Path
    lang: str
    max_len: int
    head_max_len: int
    device: Literal["cpu", "mps", "cuda", "auto"]
    threads: int


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # ---- YAML 承载（场景结构；缺键报错，YAML 残留未知键也报错）----
    name: str
    questions: dict[str, QuestionSpec]
    label_maps: list[LabelMap]
    display_names: dict[str, str]
    data: DataSpec
    policy_module: str | None
    policy: dict[str, Any]

    # ---- main.py 注入（每次运行由 argparse 提供，无兜底）----
    model_root: Path
    output_root: Path
    train: TrainSpec
    model: ModelSpec

    @model_validator(mode="after")
    def _check_refs(self):
        q_names = set(self.questions)
        for m in self.label_maps:
            if m.question not in q_names:
                raise ValueError(f"label_maps 引用了未定义的问题：{m.question}")
        if not self.label_maps:
            raise ValueError("至少需要一个 label_maps 条目")
        return self

    def model_dir(self, tag: str) -> Path:
        return self.model_root / f"{self.name}-{tag}"


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> ProjectConfig:
    """加载 YAML；overrides 为 main.py 注入的标量（点号路径 → 值）。"""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for dotted, value in (overrides or {}).items():
        node = raw
        keys = dotted.split(".")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = value
    cfg = ProjectConfig.model_validate(raw)
    # 相对路径统一按项目根解析，之后任何模块拿到的都是绝对路径。
    cfg.data.paths = [resolve(p) for p in cfg.data.paths]
    cfg.output_root = resolve(cfg.output_root)
    cfg.model_root = resolve(cfg.model_root)
    cfg.model.base_model = resolve(cfg.model.base_model)
    return cfg


# ================================================================
# 数据源与 IO
# ================================================================

Readers: dict[str, Callable[[Path], list[dict]]] = {}


def reader(fmt: str):
    def deco(fn):
        Readers[fmt] = fn
        return fn

    return deco


@reader("jsonl")
def _jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


@reader("csv")
def _csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


@reader("parquet")
def _parquet(path: Path) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def read_dataset(spec: DataSpec) -> list[dict]:
    """按配置读取全部数据文件并合并。任何一个文件缺失或为空都立刻报错。"""
    rows: list[dict] = []
    for p in spec.paths:
        if not p.exists():
            raise FileNotFoundError(f"数据文件不存在：{p}")
        part = Readers[spec.format](p)
        if not part:
            raise ValueError(f"数据为空：{p}")
        rows.extend(part)
    return rows


def write_json(path: str | Path, value) -> None:
    """allow_nan=False：出现 NaN 直接报错，不写出不合法的 JSON。"""
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    Path(path).write_text(
        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows),
        encoding="utf-8")
