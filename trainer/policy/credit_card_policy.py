"""信用卡客服意图场景的业务策略：模型管语义，本插件管业务动作。"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from trainer.policy.base import (
    BasePolicy,
    read_choice,
    read_noul,
    read_score,
    require_question,
    usage_flags,
)


class CreditCardPolicyConfig(BaseModel):
    """YAML policy: 段契约：阈值必填，未知键报错。"""
    model_config = ConfigDict(extra="forbid")

    intent_question: str = "intent"
    human_question: str = "human_requested"
    urgency_question: str = "urgency"

    min_confidence: float = Field(ge=0.0, le=1.0)    # 常规意图的置信度门槛
    safety_threshold: float = Field(ge=0.0, le=1.0)  # 资金安全类意图的降门槛
    human_threshold: float = Field(ge=0.0, le=1.0)   # “要求人工”概率达到它 → 转人工
    priority_urgency: float = Field(ge=0.0)          # 紧急程度 ≥ 它 → 优先查看

    safety_intent: str = "card_lost"
    safety_queue: str = "card_safety"
    safety_queue_name: str = "卡片安全队列"
    auto_intents: frozenset[str] = frozenset({"apply", "repay", "points"})


class CreditCardPolicy(BasePolicy):
    name = "credit_card_policy"

    def __init__(self, config: CreditCardPolicyConfig, *, urgency_levels: int):
        if urgency_levels < 2:
            raise ValueError("urgency_levels 至少为 2（score 题至少两级）")
        self.config = config
        self.urgency_levels = urgency_levels

    def read_signals(self, raw: dict) -> dict:
        flags = usage_flags(raw)
        reading = read_choice(raw, self.config.intent_question)
        probabilities = reading.probabilities or {reading.choice: reading.confidence}
        return {
            "intent": reading.choice,
            "confidence": reading.confidence,
            "probabilities": probabilities,
            "human_probability": read_noul(raw, self.config.human_question),
            "urgency": read_score(raw, self.config.urgency_question, self.urgency_levels),
            **flags,
        }

    def apply_rules(self, s: dict) -> dict:
        p = self.config
        priority = "优先查看" if s["urgency"] >= p.priority_urgency else "普通"

        # 0) 输入截断兜底
        if s["truncated"] or s["state_tokens_dropped"]:
            return self.human_review(["输入被截断，模型没有看见完整消息"], signals=s, priority=priority)

        # 1) 安全类非对称门槛：漏报资金安全事件的代价远高于误转
        p_safety = s["probabilities"].get(p.safety_intent, 0.0)
        if p_safety >= p.safety_threshold:
            return self.route(
                "urgent_handover",
                queue=p.safety_queue,
                queue_name=p.safety_queue_name,
                priority="优先查看",
                reasons=[f"涉及资金安全：p({p.safety_intent})={p_safety:.2f} ≥ {p.safety_threshold}"],
                signals=s,
            )

        # 2) 用户明确要求人工客服
        if s["human_probability"] >= p.human_threshold:
            return self.human_review(
                [f"要求人工的概率 {s['human_probability']:.3f} ≥ {p.human_threshold:.2f}"],
                signals=s,
                priority=priority,
            )

        # 3) 置信度不足 → 人工复核
        if s["confidence"] < p.min_confidence:
            return self.human_review(
                [f"置信度 {s['confidence']:.2f} 低于阈值 {p.min_confidence}"],
                signals=s,
                priority=priority,
            )

        # 4) 意图明确 → 按场景知识分发；未登记的意图默认人工
        if s["intent"] in p.auto_intents:
            return self.route(
                "auto_reply",
                queue=s["intent"],
                priority=priority,
                reasons=[f"意图明确（{s['confidence']:.2f}），转自助应答"],
                signals=s,
            )
        return self.human_review([f"意图 {s['intent']} 需人工处理"], signals=s, priority=priority)


def build_policy(cfg) -> CreditCardPolicy:
    config = CreditCardPolicyConfig.model_validate(cfg.policy)
    require_question(cfg, config.intent_question, "choice")
    require_question(cfg, config.human_question, "noul")
    urgency_q = require_question(cfg, config.urgency_question, "score")
    return CreditCardPolicy(config, urgency_levels=len(urgency_q.criteria))