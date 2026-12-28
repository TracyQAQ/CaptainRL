"""策略层公共文件：解析校验 + 决策骨架 + 插件加载，三合一。

对外只暴露本文件；场景 policy 从这里 import 所需工具：
    from trainer.policy.base import BasePolicy, require_question, read_choice, ...

分区：
  ① 解析与校验：模型输出 → 业务信号（纯函数，只依赖标准库，可离线单测）
  ② 决策骨架：BasePolicy（失败兜底 + 标准决策结构）
  ③ 插件加载：load_policy / require_question / PassthroughPolicy

约定：
- 解析失败抛 PolicyParseError，由 BasePolicy.decide 统一转人工复核，
  场景代码因此不写 try/except；
- 决策结构统一为 {action, queue, queue_name, priority, reasons, signals}。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

__all__ = [
    "PolicyParseError",
    "ChoiceReading",
    "probability",
    "read_choice",
    "read_noul",
    "read_score",
    "usage_flags",
    "DecisionPolicy",
    "PassthroughPolicy",
    "BasePolicy",
    "require_question",
    "load_policy",
]


# ================================================================
# ① 解析与校验：模型输出 → 业务信号
# ================================================================
class PolicyParseError(ValueError):
    """模型输出缺失或结构非法（含数值越界/NaN/类型不符）。"""


def _number(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PolicyParseError(f"{what}不是数值")
    if not math.isfinite(value):
        raise PolicyParseError(f"{what}不是有限数")
    return float(value)


def probability(value, what: str = "概率") -> float:
    """合法概率：数值、有限、落在 [0, 1]。"""
    v = _number(value, what)
    if not 0.0 <= v <= 1.0:
        raise PolicyParseError(f"{what}越界")
    return v


def _answer(raw: dict | None, question: str) -> dict:
    answers = (raw or {}).get("answers") or {}
    ans = answers.get(question)
    if not isinstance(ans, dict):
        raise PolicyParseError(f"缺少题目 {question!r} 的答案")
    return ans


@dataclass(frozen=True)
class ChoiceReading:
    choice: str
    confidence: float
    probabilities: dict[str, float] | None  # None：模型只给了 top + 置信度


def read_choice(
    raw: dict | None,
    question: str,
    *,
    expected_keys: set[str] | None = None,
    require_probabilities: bool = False,
) -> ChoiceReading:
    """读 choice 题：概率表完整、和为 1、choice 必须是 argmax（严格口径）。"""
    ans = _answer(raw, question)
    if ans.get("type") != "choice":
        raise PolicyParseError(f"{question!r} 不是 choice 类型")

    table: dict[str, float] | None = None
    probs = ans.get("probabilities")
    if isinstance(probs, dict) and probs:
        table = {str(k).strip(): probability(v) for k, v in probs.items()}
        if expected_keys is not None and set(table) != set(expected_keys):
            raise PolicyParseError(f"{question!r} 候选与策略配置不一致")
        if abs(sum(table.values()) - 1.0) > 0.002:
            raise PolicyParseError(f"{question!r} 概率之和不接近 1")
    elif require_probabilities:
        raise PolicyParseError(f"{question!r} 缺少概率表")

    choice = ans.get("choice")
    if not isinstance(choice, str):
        raise PolicyParseError(f"{question!r} 缺少 choice")
    choice = choice.strip()
    if expected_keys is not None and choice not in expected_keys:
        raise PolicyParseError(f"{question!r} 的 choice 不在候选内")

    if table is not None:
        if choice not in table:
            raise PolicyParseError(f"{question!r} 的 choice 不在概率表中")
        if table[choice] < max(table.values()) - 1e-6:
            raise PolicyParseError(f"{question!r} 所选选项不是最高概率")
        return ChoiceReading(choice, table[choice], table)
    return ChoiceReading(choice, probability(ans.get("confidence", ans.get("prob")), "置信度"), None)


def read_noul(raw: dict | None, question: str) -> float:
    """读 noul 题，返回 [0,1] 概率。"""
    ans = _answer(raw, question)
    if ans.get("type") != "noul":
        raise PolicyParseError(f"{question!r} 不是 noul 类型")
    return probability(ans.get("noul"), "noul 概率")


def read_score(raw: dict | None, question: str, levels: int) -> float:
    """读 score 题，保留 [0, levels-1] 内的连续期望浮点值。"""
    ans = _answer(raw, question)
    if ans.get("type") != "score":
        raise PolicyParseError(f"{question!r} 不是 score 类型")
    value = _number(ans.get("score"), "score")
    if not 0.0 <= value <= levels - 1:
        raise PolicyParseError(f"{question!r} 的 score 越界")
    return value


def usage_flags(raw: dict | None) -> dict:
    """输入健康度：截断 / 丢 token / 候选被裁剪都会让判断失真。"""
    usage = (raw or {}).get("usage")
    if not isinstance(usage, dict) or "truncated" not in usage:
        raise PolicyParseError("缺少输入截断状态")
    try:
        dropped = int(usage.get("state_tokens_dropped") or 0)
    except (TypeError, ValueError):
        raise PolicyParseError("state_tokens_dropped 不是整数")
    return {
        "truncated": bool(usage["truncated"]),
        "state_tokens_dropped": dropped,
        "options_affected": bool(usage.get("options")),
    }


# ================================================================
# ② 决策骨架
# ================================================================
class DecisionPolicy(Protocol):
    def decide(self, raw: dict | None, error: str | None = None) -> dict: ...

    @property
    def name(self) -> str: ...


class PassthroughPolicy:
    """空策略（Null Object）：policy_module 为空时的占位实现。

    decide 恒返回 None，records.jsonl 中 decision 为 null，
    表示“本场景未配置业务策略”。兜底动作属于业务决策，框架不替场景做。
    """
    name = "passthrough"

    def decide(self, raw, error=None):
        return None


class BasePolicy:
    """场景策略公共骨架：失败兜底 + 标准决策结构。

    场景 policy 只实现两步：
      read_signals(raw)     —— 把模型输出读成信号（用本文件 ① 区的函数校验）
      apply_rules(signals)  —— 按业务优先级返回决策
    """

    name: str = "base"
    manual_queue: str = "manual_review"
    manual_queue_name: str = "人工复核队列"

    # ---------------- 决策入口（模板方法） ----------------
    def decide(self, raw: dict | None, error: str | None = None) -> dict:
        if error is not None:
            return self.human_review([f"推理失败：{error}"])
        try:
            signals = self.read_signals(raw)
            return self.apply_rules(signals)
        except PolicyParseError as exc:
            return self.human_review([f"输出结构异常：{exc}"])

    # ---------------- 场景实现（必须覆盖） ----------------
    def read_signals(self, raw: dict) -> dict:
        raise NotImplementedError

    def apply_rules(self, signals: dict) -> dict:
        raise NotImplementedError

    # ---------------- 标准决策构造 ----------------
    def human_review(self, reasons, *, signals=None, priority: str = "普通") -> dict:
        return {
            "action": "human_review",
            "queue": self.manual_queue,
            "queue_name": self.manual_queue_name,
            "priority": priority,
            "reasons": list(reasons),
            "signals": signals,
        }

    def route(self, action, *, queue, queue_name=None, priority="普通",
              reasons=(), signals=None) -> dict:
        return {
            "action": action,
            "queue": queue,
            "queue_name": queue_name if queue_name is not None else queue,
            "priority": priority,
            "reasons": list(reasons),
            "signals": signals,
        }


# ================================================================
# ③ 插件加载与加载期校验
# ================================================================
def require_question(cfg, name: str, qtype: str):
    """build_policy 的加载期校验：题目存在且类型匹配，错误提前到启动时。"""
    q = cfg.questions.get(name)
    if q is None:
        raise ValueError(f"policy 引用的题目 {name!r} 在配置 questions 中不存在")
    if q.type != qtype:
        raise ValueError(f"题目 {name!r} 必须是 {qtype} 类型，实际是 {q.type!r}")
    return q


def load_policy(cfg):
    """按配置实例化策略插件；cfg.policy_module 为空时使用 PassthroughPolicy。"""
    if not getattr(cfg, "policy_module", None):
        return PassthroughPolicy()
    import importlib

    module = importlib.import_module(cfg.policy_module)
    if not hasattr(module, "build_policy"):
        raise ValueError(f"{cfg.policy_module} 缺少 build_policy(cfg) 入口")
    return module.build_policy(cfg)