"""新题型只需 @metric 注册指标、@extractor 注册预测提取，评测入口不用改。"""
from __future__ import annotations

import math
from collections import Counter
from statistics import mean
from typing import Callable

from trainer.utils import QuestionSpec, normalize_label

# 指标注册表：qtype -> 指标函数，签名 fn(pairs) -> dict
Registry: dict[str, Callable] = {}
# 预测提取注册表：qtype -> 从模型原始输出中提取预测值的函数
# 签名 fn(answers: dict, q: QuestionSpec) -> str | float | None
# 无法得到有效预测时返回 None（计入 invalid_rate）。
Extractors: dict[str, Callable] = {}


def metric(qtype: str):
    def deco(fn):
        Registry[qtype] = fn
        return fn
    return deco


def extractor(qtype: str):
    def deco(fn):
        Extractors[qtype] = fn
        return fn
    return deco


# ================================================================ 预测提取


@extractor("choice")
def _choice_pred(ans: dict, q: QuestionSpec) -> str | None:
    """模型输出必须是 {type: "choice", choice: <key>}，且 key 在候选内。"""
    if ans.get("type") != "choice":
        return None
    choice = ans.get("choice")
    return choice if choice in q.criteria else None


@extractor("noul")
def _noul_pred(ans: dict, q: QuestionSpec) -> str | None:
    """noul 输出是 [0,1] 浮点概率；缺失、非数值、NaN 或越界一律视为无效。"""
    value = ans.get("noul")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        return None
    return "true" if value >= 0.5 else "false"


@extractor("score")
def _score_pred(ans: dict, q: QuestionSpec) -> float | None:
    """score 输出为连续期望等级；校验有限性与 [0, len(criteria)-1] 范围，保留浮点值。"""
    if ans.get("type") != "score":
        return None
    value = ans.get("score")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    max_level = float(len(q.criteria) - 1)
    if not math.isfinite(val) or not (0.0 <= val <= max_level):
        return None
    return val


# ================================================================ 统计工具


def _labeled(pairs: list[tuple]) -> list[tuple]:
    """gold 与 pred 都有效的对；所有指标只在这些对上统计。"""
    return [(e, p) for e, p in pairs if e is not None and p is not None]


def _invalid_rate(pairs: list[tuple]) -> float | None:
    """预测无效（模型未给出可用输出）的比例。"""
    return round(sum(p is None for _, p in pairs) / len(pairs), 4) if pairs else None


def _missing_gold_rate(pairs: list[tuple]) -> float | None:
    """标注缺失（或无法规范化到答案域）的比例。"""
    return round(sum(e is None for e, _ in pairs) / len(pairs), 4) if pairs else None


def _to_float_or_none(val) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


# ================================================================ 指标实现


@metric("choice")
def choice_metrics(pairs: list[tuple]) -> dict:
    """pairs: [(gold|None, pred|None), ...]，gold/pred 均为候选 key 字符串。"""
    labeled = _labeled(pairs)
    n = len(labeled)
    classes = sorted({e for e, _ in labeled} | {p for _, p in labeled})
    per_class = {}
    for c in classes:
        tp = sum(e == c and p == c for e, p in labeled)
        fn = sum(e == c and p != c for e, p in labeled)
        per_class[c] = {"recall": round(tp / (tp + fn), 4) if tp + fn else None}
    return {
        "accuracy": round(sum(e == p for e, p in labeled) / n, 4) if n else None,
        "confusion_matrix": {f"{e}->{p}": cnt for (e, p), cnt in Counter(labeled).items()},
        "per_class_recall": per_class,
        "invalid_rate": _invalid_rate(pairs),
        "missing_gold_rate": _missing_gold_rate(pairs),
    }


@metric("noul")
def noul_metrics(pairs: list[tuple]) -> dict:
    """gold/pred 均为 normalize 后的 "true" / "false" 字符串。"""
    labeled = [(e == "true", p == "true") for e, p in _labeled(pairs)]
    n = len(labeled)
    tp = sum(g and p_ for g, p_ in labeled)
    positives = sum(g for g, _ in labeled)
    return {
        "accuracy": round(sum(g == p_ for g, p_ in labeled) / n, 4) if n else None,
        "positive_recall": round(tp / positives, 4) if positives else None,
        "invalid_rate": _invalid_rate(pairs),
        "missing_gold_rate": _missing_gold_rate(pairs),
    }


@metric("score")
def score_metrics(pairs: list[tuple]) -> dict:
    """gold 为规范化等级标签，pred 为连续期望浮点值；计算连续 MAE 与四舍五入命中率。"""
    numeric_pairs: list[tuple[float, float]] = []
    for gold, pred in _labeled(pairs):
        g = _to_float_or_none(gold)
        p = _to_float_or_none(pred)
        if g is not None and p is not None:
            numeric_pairs.append((g, p))

    n = len(numeric_pairs)
    return {
        "mae": round(mean(abs(g - p) for g, p in numeric_pairs), 4) if n else None,
        "rounded_accuracy": round(sum(round(p) == round(g) for g, p in numeric_pairs) / n, 4) if n else None,
        "invalid_rate": _invalid_rate(pairs),
        "missing_gold_rate": _missing_gold_rate(pairs),
    }


# ================================================================ 评测入口


def evaluate_predictions(cfg, records: list[dict]) -> dict:
    """records: [{row, model_output, error, ...}]，按 label_maps 逐题汇总。
    只依赖模型输出与数据里的标签列，不依赖模型栈——可离线对已保存结果重算。"""
    result = {"questions": {}}
    for m in cfg.label_maps:
        q = cfg.questions[m.question]
        if q.type not in Extractors:
            raise KeyError(f"题型 {q.type!r} 未注册 extractor（用 @extractor 注册）")
        if q.type not in Registry:
            raise KeyError(f"题型 {q.type!r} 未注册 metric（用 @metric 注册）")
        pairs = []
        for r in records:
            raw = r.get("model_output")
            pred = None
            if raw and not r.get("error"):
                ans = (raw.get("answers") or {}).get(m.question) or {}
                pred = Extractors[q.type](ans, q)
            gold = normalize_label(r["row"].get(m.column), q)
            pairs.append((gold, pred))
        result["questions"][m.question] = Registry[q.type](pairs)
    result["model_failures"] = sum(bool(r.get("error")) for r in records)
    return result