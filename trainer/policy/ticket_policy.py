"""工单分流业务策略。场景知识全部由 build_policy(cfg) 注入，不 import 模型依赖。"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from trainer.policy.base import BasePolicy, require_question, read_choice, read_noul, read_score, usage_flags


class TicketPolicyConfig(BaseModel):
    """YAML policy: 段契约。阈值必填，未知键报错。"""
    model_config = ConfigDict(extra="forbid")

    threshold: float = Field(ge=0.0, le=1.0)  # 所选部门概率低于它 → 转人工
    margin: float = Field(ge=0.0, le=1.0)  # 前两名概率差低于它 → 转人工
    human_threshold: float = Field(ge=0.0, le=1.0)  # “要求人工”概率达到它 → 转人工
    priority_urgency: float = Field(ge=0.0)  # 紧急程度 ≥ 它 → 优先查看

    department_question: str = "department"
    human_question: str = "human_requested"
    urgency_question: str = "urgency"
    other_option: str = "other"
    manual_queue_name: str = "人工复核队列"
    auto_reason: str = "部门概率及领先幅度达到当前规则，且没有触发人工条件"


class TicketPolicy(BasePolicy):
    name = "ticket_router"

    def __init__(self, config: TicketPolicyConfig, *, display_names: dict[str, str], urgency_levels: int):
        if not display_names:
            raise ValueError("display_names 不能为空：至少要提供部门选项的中文名")
        if urgency_levels < 2:
            raise ValueError("urgency_levels 至少为 2（score 题至少两级）")
        self.config = config
        self.display_names = dict(display_names)
        self.urgency_levels = urgency_levels
        self.manual_queue_name = config.manual_queue_name

    # ---- 1) 读信号：只做解析与校验 ----
    def read_signals(self, raw: dict) -> dict:
        flags = usage_flags(raw)
        dept = read_choice(
            raw, self.config.department_question,
            expected_keys=set(self.display_names), require_probabilities=True,
        )
        ordered = sorted(dept.probabilities.values(), reverse=True)
        return {
            "team": dept.choice,
            "probabilities": dept.probabilities,
            "top_probability": dept.confidence,
            "margin": ordered[0] - ordered[1] if len(ordered) > 1 else 1.0,  # 修掉单候选 IndexError
            "human_probability": read_noul(raw, self.config.human_question),
            "urgency": read_score(raw, self.config.urgency_question, self.urgency_levels),
            **flags,
        }

    # ---- 2) 套规则：按固定顺序收集转人工原因，原因为空才自动分流 ----
    def apply_rules(self, s: dict) -> dict:
        p = self.config
        reasons: list[str] = []
        if s["truncated"] or s["state_tokens_dropped"]:
            reasons.append("输入被截断，模型没有看见完整消息")
        if s["options_affected"]:
            reasons.append("候选描述受 token 预算影响")
        if s["human_probability"] >= p.human_threshold:
            reasons.append(f"要求人工的概率 {s['human_probability']:.3f} ≥ {p.human_threshold:.2f}")
        if s["team"] == p.other_option:
            reasons.append(f"模型选择{self.display_names.get(p.other_option, p.other_option)}")
        if s["top_probability"] < p.threshold:
            reasons.append(f"部门概率 {s['top_probability']:.3f} < {p.threshold:.2f}")
        if s["margin"] < p.margin:
            reasons.append(f"前两名概率差 {s['margin']:.3f} < {p.margin:.2f}")

        priority = "优先查看" if s["urgency"] >= p.priority_urgency else "普通"
        if reasons:
            return self.human_review(reasons, signals=s, priority=priority)
        return self.route(
            "auto_route",
            queue=s["team"],
            queue_name=self.display_names.get(s["team"], s["team"]),
            priority=priority,
            reasons=[p.auto_reason],
            signals=s,
        )


def build_policy(cfg) -> TicketPolicy:
    """框架入口：load_policy(cfg) 会调用本函数。"""
    config = TicketPolicyConfig.model_validate(cfg.policy)
    require_question(cfg, config.department_question, "choice")
    require_question(cfg, config.human_question, "noul")
    require_question(cfg, config.urgency_question, "score")

    dept_options = list(cfg.questions[config.department_question].criteria.keys())
    if config.other_option not in dept_options:
        raise ValueError(f"other_option={config.other_option!r} 不在候选 {dept_options} 里")

    display_names = dict(cfg.display_names)
    for opt in dept_options:
        display_names.setdefault(opt, opt)
    if set(display_names) != set(dept_options):  # 提前失败，而不是每次决策都转人工
        raise ValueError(f"display_names 与部门候选不一致：多了 {sorted(set(display_names) - set(dept_options))}")

    return TicketPolicy(
        config,
        display_names=display_names,
        urgency_levels=len(cfg.questions[config.urgency_question].criteria),
    )
