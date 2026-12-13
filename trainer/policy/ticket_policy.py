"""工单分流业务策略：原 policy.py 的完整迁移（插件化改造）。

场景知识（题目名、部门显示名、阈值、兜底选项）全部由 build_policy(cfg) 从
ProjectConfig 注入；本模块不 import questions.py，也不 import 任何模型依赖。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from trainer.utils import ProjectConfig

__all__ = ["PolicyParams", "TicketPolicy", "build_policy", "decide"]


# ================================================================ 参数对象


@dataclass(frozen=True)
class PolicyParams:
    """业务阈值。前三个与原版含义完全一致。frozen=True 表示创建后不能改；
    想换阈值，用 dataclasses.replace 复制一份（与原版一致）。"""

    # 所选部门的概率低于它，转人工。
    threshold: float = 0.80
    # 第一名与第二名的概率差低于它，转人工。
    margin: float = 0.15
    # “要求人工”的概率达到它，转人工。
    human_threshold: float = 0.65
    # 紧急程度 ≥ 它时，优先级标记为“优先查看”。原版硬编码 1.5（三级量表的第 2 级）。
    priority_urgency: float = 1.5

    def __post_init__(self) -> None:
        for name in ("threshold", "margin", "human_threshold"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} 必须是 0 到 1 之间的有限数值")
        if not math.isfinite(self.priority_urgency) or self.priority_urgency < 0:
            raise ValueError("priority_urgency 必须是 ≥ 0 的有限数值")

    @classmethod
    def from_config(cls, params: dict[str, Any] | None) -> "PolicyParams":
        """从 YAML 的 policy 段构造；未知键直接报错。"""
        params = dict(params or {})
        known = {f.name for f in fields(cls)}
        unknown = set(params) - known
        if unknown:
            raise ValueError(f"policy 配置含未知字段 {sorted(unknown)}，可用字段：{sorted(known)}")
        return cls(**params)


# ================================================================ 工具函数


def _prob(value: Any) -> float:
    """确认一个值是合法概率。不是数值、是布尔值、NaN、无穷或越界，都报错。（原样保留）"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("概率不是数值")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("概率越界或不是有限数")
    return float(value)


# ================================================================ 策略实现


class TicketPolicy:
    """实现 DecisionPolicy 接口的工单分流规则。所有场景知识在构造时注入。"""

    def __init__(
            self,
            params: PolicyParams | None = None,
            *,
            display_names: dict[str, str],
            department_question: str = "department",
            human_question: str = "human_requested",
            urgency_question: str = "urgency",
            other_option: str = "other",
            manual_queue_name: str = "人工复核队列",
            auto_reason: str = "部门概率及领先幅度达到当前规则，且没有触发人工条件",
            urgency_levels: int = 3,
    ) -> None:
        self.params = params or PolicyParams()
        self.display_names = dict(display_names)
        if not self.display_names:
            raise ValueError("display_names 不能为空：至少要提供部门选项的中文名")
        self.department_question = department_question
        self.human_question = human_question
        self.urgency_question = urgency_question
        self.other_option = other_option
        self.manual_queue_name = manual_queue_name
        self.auto_reason = auto_reason
        if urgency_levels < 2:
            raise ValueError("urgency_levels 至少为 2（score 题至少两级）")
        self.urgency_levels = urgency_levels

    @property
    def name(self) -> str:
        return "ticket_router"

    # ---------------- 决策入口（DecisionPolicy 接口） ----------------

    def decide(self, raw: dict | None, error: str | None = None) -> dict:
        """返回一个本地队列动作及触发原因；失败时保留工单，送人工队列。"""
        if error:
            return self._manual([f"推理失败：{error}"])
        try:
            usage = raw["usage"]
            if "truncated" not in usage:
                raise ValueError("缺少输入截断状态")
            signals = self.read_signals(raw)

            reasons: list[str] = []
            if usage["truncated"] or usage.get("state_tokens_dropped", 0):
                reasons.append("输入被截断，模型没有看见完整消息")
            if usage.get("options"):
                reasons.append("候选描述受 token 预算影响")

            p = self.params
            if signals["human_probability"] >= p.human_threshold:
                reasons.append(
                    f"要求人工的概率 {signals['human_probability']:.3f} ≥ {p.human_threshold:.2f}")
            if signals["team"] == self.other_option:
                reasons.append(f"模型选择{self.display_names.get(self.other_option, self.other_option)}")
            if signals["top_probability"] < p.threshold:
                reasons.append(f"部门概率 {signals['top_probability']:.3f} < {p.threshold:.2f}")
            if signals["margin"] < p.margin:
                reasons.append(f"前两名概率差 {signals['margin']:.3f} < {p.margin:.2f}")

            if reasons:
                return self._manual(reasons, signals)

            return {
                "action": "auto_route",
                "queue": signals["team"],
                "queue_name": self.display_names.get(signals["team"], signals["team"]),
                "priority": "优先查看" if signals["urgency"] >= p.priority_urgency else "普通",
                "reasons": [self.auto_reason],
                "signals": signals,
            }
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            return self._manual([f"输出结构异常：{exc}"])

    # ---------------- 信号读取与校验 ----------------

    def read_signals(self, raw: dict) -> dict:
        """校验业务实际使用的字段。不把标签或评测结果用于决策。"""
        answers = raw["answers"]

        department = answers[self.department_question]
        if department.get("type") != "choice":
            raise ValueError("department 不是 Choice")

        dist = department["probabilities"]
        if set(dist) != set(self.display_names):
            raise ValueError("部门候选与本策略配置不一致")
        probs = {key: _prob(value) for key, value in dist.items()}
        if abs(sum(probs.values()) - 1.0) > 0.002:
            raise ValueError("部门概率之和不接近 1")

        team = department["choice"]
        if team not in probs or probs[team] < max(probs.values()) - 1e-6:
            raise ValueError("所选部门不是最高概率选项")

        human = answers[self.human_question]
        urgency = answers[self.urgency_question]
        if human.get("type") != "noul" or urgency.get("type") != "score":
            raise ValueError("Noul / Score 类型不匹配")
        human_p = _prob(human["noul"])

        score = urgency["score"]
        if (isinstance(score, bool) or not isinstance(score, (int, float))
                or not math.isfinite(score) or not 0 <= score <= self.urgency_levels - 1):
            raise ValueError(f"紧急程度必须在 0 到 {self.urgency_levels - 1} 之间")

        ordered = sorted(probs.values(), reverse=True)
        return {
            "team": team,
            "probabilities": probs,
            "top_probability": probs[team],
            "margin": ordered[0] - ordered[1],
            "human_probability": human_p,
            "urgency": float(score),
        }

    # ---------------- 转人工动作 ----------------

    def _manual(self, reasons: list[str], signals: dict | None = None) -> dict:
        return {
            "action": "human_review",
            "queue": "manual_review",
            "queue_name": self.manual_queue_name,
            "priority": ("优先查看" if signals and signals["urgency"] >= self.params.priority_urgency
                         else "普通"),
            "reasons": reasons,
            "signals": signals,
        }


# ================================================================ 兼容 shim


def decide(raw: dict | None, policy: TicketPolicy, error: str | None = None) -> dict:
    """旧调用兼容：原 demo.py / evaluation.py 用 decide(raw, policy, error)。
    新代码请直接调用 policy.decide(raw, error)。"""
    return policy.decide(raw, error)


# ================================================================ 工厂


def build_policy(cfg: "ProjectConfig") -> TicketPolicy:
    """框架入口：load_policy(cfg) 会调用本函数，从 ProjectConfig 解析全部场景知识。"""
    raw = dict(getattr(cfg, "policy", None) or {})

    department_q = raw.pop("department_question", "department")
    human_q = raw.pop("human_requested_question", "human_requested")
    urgency_q = raw.pop("urgency_question", "urgency")
    other_option = raw.pop("other_option", "other")
    manual_queue_name = raw.pop("manual_queue_name", "人工复核队列")
    auto_reason = raw.pop("auto_reason", "部门概率及领先幅度达到当前规则，且没有触发人工条件")

    threshold_keys = {"threshold", "margin", "human_threshold", "priority_urgency"}
    thresholds = {k: raw.pop(k) for k in list(raw) if k in threshold_keys}
    if raw:
        raise ValueError(f"policy 配置含未知字段 {sorted(raw)}")

    for q in (department_q, human_q, urgency_q):
        if q not in cfg.questions:
            raise ValueError(f"policy 引用的题目 {q!r} 在配置 questions 中不存在")
    if cfg.questions[department_q].type != "choice":
        raise ValueError(f"题目 {department_q!r} 必须是 choice 类型")
    if cfg.questions[human_q].type != "noul":
        raise ValueError(f"题目 {human_q!r} 必须是 noul 类型")
    if cfg.questions[urgency_q].type != "score":
        raise ValueError(f"题目 {urgency_q!r} 必须是 score 类型")

    dept_options = list(cfg.questions[department_q].criteria.keys())
    if other_option not in dept_options:
        raise ValueError(f"other_option={other_option!r} 不在 {department_q!r} 的候选 {dept_options} 里")

    display_names = dict(cfg.display_names)
    for opt in dept_options:
        display_names.setdefault(opt, opt)

    return TicketPolicy(
        PolicyParams.from_config(thresholds),
        display_names=display_names,
        department_question=department_q,
        human_question=human_q,
        urgency_question=urgency_q,
        other_option=other_option,
        manual_queue_name=manual_queue_name,
        auto_reason=auto_reason,
        urgency_levels=len(cfg.questions[urgency_q].criteria),
    )
