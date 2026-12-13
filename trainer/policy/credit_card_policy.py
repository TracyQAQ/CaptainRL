"""credit_card_policy.py — 信用卡客服意图场景的业务策略（场景层插件）。

分工：模型负责语义判断（这条消息是什么意图），本插件负责业务动作
（自助应答 / 人工复核 / 紧急转接）。调阈值、改动作只动 YAML 的
policy: 段，不需要重新训练。

YAML 用法：
    policy_module: trainer.policy.credit_card_policy
    policy:
      min_confidence: 0.60
      safety_threshold: 0.30
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

# ---- 场景词汇：意图 → 处理方式。行业知识住在场景层，框架不认识这些词 ----
_SAFETY_INTENT = "card_lost"                             # 挂失/盗刷等资金安全类
_AUTO_INTENTS = frozenset({"apply", "repay", "points"})  # 可自助/知识库应答


class CreditCardPolicyConfig(BaseModel):
    """YAML policy: 段的契约；extra=forbid，拼错键在校验阶段即报错。

    两个阈值设为必填：它们是部署决策，必须显式写进 YAML，不提供代码默认值。
    """

    model_config = ConfigDict(extra="forbid")

    min_confidence: float = Field(ge=0.0, le=1.0)
    safety_threshold: float = Field(ge=0.0, le=1.0)


@dataclass(frozen=True)
class CreditCardPolicy:
    config: CreditCardPolicyConfig

    @property
    def name(self) -> str:
        return "credit_card_policy"

    def decide(self, raw: dict | None, error: str | None = None) -> dict:
        """输入 records 行的 model_output 与 error，输出业务决策。

        规则优先级：推理失败 > 资金安全信号 > 置信度不足 > 按意图分发。
        """
        # ① fail-safe：推理失败 → 人工
        if error is not None:
            return {"action": "human_review", "reason": f"推理失败：{error}"}

        parsed = self._top_choice(raw)
        if parsed is None:
            return {"action": "human_review", "reason": "模型输出缺失或格式非法"}
        intent, conf, probs = parsed

        # ② 安全类非对称门槛：盗刷/挂失信号足够强就紧急转接——即使 top 意图
        #    是别的（如"账单问题+卡被吞"），漏报资金安全事件的代价远高于误转
        p_safety = probs.get(_SAFETY_INTENT, 0.0)
        if p_safety >= self.config.safety_threshold:
            return {
                "action": "urgent_handover",
                "queue": "card_safety",
                "intent": intent,
                "reason": f"涉及资金安全：p(card_lost)={p_safety:.2f} ≥ {self.config.safety_threshold}",
                "score": p_safety,
            }

        # ③ 置信度不足 → 人工复核
        if conf < self.config.min_confidence:
            return {
                "action": "human_review",
                "intent": intent,
                "reason": f"置信度 {conf:.2f} 低于阈值 {self.config.min_confidence}",
                "score": conf,
            }

        # ④ 意图明确 → 按场景知识分发；未登记的意图走默认分支（人工），扩展时安全
        if intent in _AUTO_INTENTS:
            return {"action": "auto_reply", "intent": intent,
                    "reason": f"意图明确（{conf:.2f}），转自助应答", "score": conf}
        return {"action": "human_review", "intent": intent,
                "reason": f"意图 {intent} 需人工处理", "score": conf}

    @staticmethod
    def _top_choice(raw: dict | None) -> tuple[str, float, dict[str, float]] | None:
        """解析 intent 题的模型输出，返回 (top意图, 置信度, 概率表)。

        严格校验（与 ticket_policy._prob 同风格）：脏值（bool、NaN、非数值）
        一律剔除；解析不了返回 None，由 decide 走人工复核兜底。
        """
        ans = ((raw or {}).get("answers") or {}).get("intent")
        if not isinstance(ans, dict):
            return None

        # 形态一（首选）：完整概率表，可支持安全类的非对称门槛
        probs = ans.get("probabilities")
        if isinstance(probs, dict) and probs:
            clean = {
                str(k).strip(): float(v)
                for k, v in probs.items()
                if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)
            }
            if clean:
                top = max(clean, key=clean.get)
                return top, clean[top], clean

        # 形态二（兼容）：只给 top 与置信度；此时安全类门槛只能命中 top 本身
        choice, conf = ans.get("choice"), ans.get("confidence", ans.get("prob"))
        if (
            isinstance(choice, str)
            and not isinstance(conf, bool)
            and isinstance(conf, (int, float))
            and math.isfinite(conf)
        ):
            return choice.strip(), float(conf), {choice.strip(): float(conf)}

        return None


def build_policy(cfg) -> CreditCardPolicy:
    """base.load_policy 的约定入口。"""
    return CreditCardPolicy(config=CreditCardPolicyConfig.model_validate(cfg.policy))
