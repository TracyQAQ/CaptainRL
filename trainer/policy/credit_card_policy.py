"""信用卡客服意图场景的业务策略：模型管语义，本插件管业务动作。"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from trainer.policy.base import BasePolicy, require_question, read_choice


class CreditCardPolicyConfig(BaseModel):
    """YAML policy: 段契约：阈值必填，未知键报错。"""
    model_config = ConfigDict(extra="forbid")

    intent_question: str = "intent"
    min_confidence: float = Field(ge=0.0, le=1.0)  # 常规意图的置信度门槛
    safety_threshold: float = Field(ge=0.0, le=1.0)  # 资金安全类意图的降门槛
    safety_intent: str = "card_lost"  # 场景词汇也进配置，改词不用改代码
    safety_queue: str = "card_safety"
    safety_queue_name: str = "卡片安全队列"
    auto_intents: frozenset[str] = frozenset({"apply", "repay", "points"})


class CreditCardPolicy(BasePolicy):
    name = "credit_card_policy"

    def __init__(self, config: CreditCardPolicyConfig):
        self.config = config

    def read_signals(self, raw: dict) -> dict:
        reading = read_choice(raw, self.config.intent_question)
        # 概率表缺失时退化为 {top: confidence}，安全门槛只能命中 top 本身
        probabilities = reading.probabilities or {reading.choice: reading.confidence}
        return {"intent": reading.choice, "confidence": reading.confidence, "probabilities": probabilities}

    def apply_rules(self, s: dict) -> dict:
        p = self.config

        # ① 安全类非对称门槛：漏报资金安全事件的代价远高于误转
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

        # ② 置信度不足 → 人工复核
        if s["confidence"] < p.min_confidence:
            return self.human_review([f"置信度 {s['confidence']:.2f} 低于阈值 {p.min_confidence}"], signals=s)

        # ③ 意图明确 → 按场景知识分发；未登记的意图默认人工
        if s["intent"] in p.auto_intents:
            return self.route("auto_reply", queue=s["intent"],
                              reasons=[f"意图明确（{s['confidence']:.2f}），转自助应答"], signals=s)
        return self.human_review([f"意图 {s['intent']} 需人工处理"], signals=s)


def build_policy(cfg) -> CreditCardPolicy:
    config = CreditCardPolicyConfig.model_validate(cfg.policy)
    require_question(cfg, config.intent_question, "choice")  # 加载期校验，错误提前暴露
    return CreditCardPolicy(config)
