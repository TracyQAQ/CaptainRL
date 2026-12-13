"""策略插件接口。业务规则是场景知识，不通用化，只插件化。"""
from __future__ import annotations

from typing import Protocol, TYPE_CHECKING

if TYPE_CHECKING:
    from trainer.utils import ProjectConfig


class DecisionPolicy(Protocol):
    def decide(self, raw: dict | None, error: str | None = None) -> dict: ...

    @property
    def name(self) -> str: ...


class PassthroughPolicy:
    """空策略（Null Object）：policy_module 为 null 时的占位实现。

    不做任何业务决策，decide 恒返回 None；records.jsonl 中 decision
    为 null，表示"本场景未配置业务策略"。
    保守兜底（如转人工、进复核队列）属于业务决策，应由场景自己的
    policy 插件实现——框架不替场景做业务决定。
    """
    name = "passthrough"

    def decide(self, raw, error=None):
        return None


def load_policy(cfg: "ProjectConfig"):
    """按配置实例化策略插件；cfg.policy_module 为空时使用 PassthroughPolicy。"""
    if not getattr(cfg, "policy_module", None):
        return PassthroughPolicy()
    import importlib
    return importlib.import_module(cfg.policy_module).build_policy(cfg)
