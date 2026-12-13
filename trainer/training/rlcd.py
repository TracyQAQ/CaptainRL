"""RLCD 训练核心（进程内实现，替代 laya.train.finetune 黑盒）。

移植自官方 laya_finetune_typed_decisions 流程（RLCD 损失、σ 退火、温度校准与官方一致），
数据入口改为本框架的 rows + label_maps：
- 题目定义来自 cfg.questions（YAML）
- 目标分布由 normalize_label 规范化后的硬标签构造成 one-hot
  （附件的 gold 自带软概率分布；本框架只有硬标签，one-hot 是忠实映射，后续可扩展软标签）

流程：预处理(items) → RLCD 微调(组内噪声探索 + 严格正则奖励 + REINFORCE + CE 锚定)
      → 温度校准(LBFGS, 每题型一个温度) → 落盘 checkpoint（laya.load 可直接加载）。

RLCD 超参（组大小、σ 退火、奖励权重、校准等）承载于 TrainSpec（trainer/utils.py），
取值全部来自 main.py 的 CLI 旗标（默认值定义在 argparse 中），经 load_config 的标量
覆盖通道注入；YAML 不含 train 段（TrainSpec 为 extra="forbid"，未知键直接拒绝）。
"""
from __future__ import annotations

import json
import logging
import random
import shutil
import time
from pathlib import Path

import torch

from trainer.utils import normalize_label, write_json

log = logging.getLogger("trainer")

QTYPE_NAMES = ("choice", "score", "noul")  # qtype id → 名称（与 laya QTYPES 序一致）


# ---------- 数据：框架标签 → RLCD 目标分布 / 训练 items ----------

def _gold_probabilities(q, raw_label):
    """框架的单标签标注 → 目标概率分布（one-hot）；无法规范化返回 None。"""
    lab = normalize_label(raw_label, q)
    if lab is None:
        return None
    if q.type == "choice":
        keys = list(q.criteria.keys())
        if lab not in keys:
            return None
        return {k: (1.0 if k == lab else 0.0) for k in keys}
    if q.type == "noul":
        flag = lab.lower() == "true" if isinstance(lab, str) else bool(lab)
        return {"false": 0.0 if flag else 1.0, "true": 1.0 if flag else 0.0}
    if q.type == "score":
        n = len(q.criteria)
        i = int(lab)
        if not 0 <= i < n:
            return None
        return {str(j): (1.0 if j == i else 0.0) for j in range(n)}
    return None


def build_training_item(tok, laya_cfg, state_text, q, probs):
    """单题 → {ids, markers, qtype, target, label}；marker 数不匹配（截断）返回 None。

    与附件 build_training_item 逐行同构，仅题目来源不同（cfg.questions 而非数据行）。
    """
    from laya.common import QTYPES, build_sequence, render_options

    t, crit = q.type, q.criteria
    if t == "choice":
        keys = list(crit.keys())
        target = [probs.get(k, 0.0) for k in keys]
    elif t == "noul":
        target = [probs.get("false", 0.5), probs.get("true", 0.5)]
    else:  # score
        n = len(crit)
        target = [probs.get(str(i), 0.0) for i in range(n)]
    s = sum(target)
    target = [v / s for v in target] if s > 0 else [1.0 / len(target)] * len(target)
    label = target.index(max(target))
    k = len(render_options({"t": t, "crit": crit}))
    seq, markers = build_sequence(
        tok, state_text, {"t": t, "ins": q.instructions, "crit": crit},
        laya_cfg["max_len"], laya_cfg["head_max_len"])
    if len(markers) != k:
        return None
    return {"ids": seq, "markers": markers, "qtype": QTYPES[t], "target": target, "label": label}


def prepare_items(cfg, rows, tok, laya_cfg):
    """已校验 rows → 训练 items。标签经 label_maps 取列，题目定义取 cfg.questions。"""
    items, skipped = [], 0
    for row in rows:
        text = row.get(cfg.data.text_column, "")
        for lm in cfg.label_maps:
            q = cfg.questions[lm.question]
            raw = row.get(lm.column)
            if raw is None:
                continue
            probs = _gold_probabilities(q, raw)
            if probs is None:
                skipped += 1
                continue
            it = build_training_item(tok, laya_cfg, text, q, probs)
            if it is None:
                skipped += 1
                continue
            items.append(it)
    if skipped:
        log.warning("预处理跳过 %d 个题目样本（标签越界或序列超长截断）", skipped)
    return items


def collate_train_batch(items, pad_id):
    """张量批打包（与附件逐行一致）。"""
    n, L = len(items), max(len(it["ids"]) for it in items)
    kmax = max(len(it["markers"]) for it in items)
    ids = torch.full((n, L), pad_id, dtype=torch.long)
    att = torch.zeros((n, L), dtype=torch.long)
    mpos = torch.zeros((n, kmax), dtype=torch.long)
    mmask = torch.zeros((n, kmax), dtype=torch.bool)
    target = torch.zeros((n, kmax), dtype=torch.float32)
    for i, it in enumerate(items):
        ids[i, :len(it["ids"])] = torch.tensor(it["ids"])
        att[i, :len(it["ids"])] = 1
        k = len(it["markers"])
        mpos[i, :k] = torch.tensor(it["markers"])
        mmask[i, :k] = True
        target[i, :len(it["target"])] = torch.tensor(it["target"], dtype=torch.float32)
    return {"input_ids": ids, "attention_mask": att, "marker_pos": mpos, "marker_mask": mmask,
            "target": target, "qtype": torch.tensor([it["qtype"] for it in items]),
            "label": torch.tensor([it["label"] for it in items])}


# ---------- 温度校准（与附件逐行一致） ----------

def fit_one_temp(sel):
    if len(sel) < 10:
        return 1.0
    kmax = max(len(z) for z, _ in sel)
    Z = torch.full((len(sel), kmax), -1e4)
    T = torch.zeros((len(sel), kmax))
    for i, (z, t) in enumerate(sel):
        Z[i, :len(z)] = torch.tensor(z)
        T[i, :len(t)] = torch.tensor(t, dtype=torch.float32)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = -(T * torch.log_softmax(Z / log_t.exp(), -1)).sum(-1).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.clamp(log_t.exp(), 0.1, 10.0).item())


# ---------- 轻量验证集准确率（训练前后各一次，供 manifest） ----------

@torch.no_grad()
def _quick_accuracy(model, items, pad_id, device, chunk=32):
    if not items:
        return None
    use_amp = device.type == "cuda"
    model.eval()
    hits = 0
    for i in range(0, len(items), chunk):
        sub = items[i:i + chunk]
        batch = collate_train_batch(sub, pad_id)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits, _ = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                              batch["marker_pos"].to(device), batch["marker_mask"].to(device),
                              batch["qtype"].to(device))
        logits = logits.float().cpu()
        for j, it in enumerate(sub):
            hits += float(logits[j, :len(it["markers"])].argmax().item() == it["label"])
    model.train()
    return hits / len(items)


# ---------- 阶段快照：带全局步数命名 + 按份数轮转 ----------

def _save_snapshot(model_dir, model, tok, step: int, epoch: int, keep: int,
                   extra: dict | None = None) -> Path:
    """保存阶段快照到 {model_dir}/checkpoint_step_{step:06d}/，并轮转旧快照。

    目录名必须带 step：旧实现固定写 checkpoint_latest，每次保存覆盖上一次，
    历史阶段全部丢失。快照只含权重三件套 + meta，不含优化器状态——
    用于回看训练过程 / 挑选最佳权重，不能用于断点续训。
    """
    from safetensors.torch import save_file

    root = Path(model_dir)
    ckpt = root / f"checkpoint_step_{step:06d}"
    ckpt.mkdir(parents=True, exist_ok=True)
    sd = {kk: v.half().contiguous().cpu() for kk, v in model.state_dict().items()}
    save_file(sd, str(ckpt / "model.safetensors"))
    model.encoder.config.save_pretrained(str(ckpt / "encoder"))
    tok.save_pretrained(str(ckpt / "tokenizer"))
    write_json(ckpt / "checkpoint_meta.json", {"step": step, "epoch": epoch, **(extra or {})})

    # 轮转：keep > 0 时按 step 升序只保留最新 keep 份；keep = 0 保留全部
    if keep > 0:
        snaps = sorted(root.glob("checkpoint_step_*"),
                       key=lambda p: int(p.name.rsplit("_", 1)[1]))
        for old in snaps[:-keep]:
            shutil.rmtree(old, ignore_errors=True)
            log.info("快照轮转：删除旧快照 %s（保留最新 %d 份）", old.name, keep)  # ← 新增：删除不再静默

    return ckpt


# ---------- 主训练入口 ----------

def train_rlcd(cfg, base_dir, output_dir, train_rows, val_rows) -> dict:
    from safetensors.torch import load_file, save_file
    from transformers import AutoTokenizer
    from laya.agent import _fix_tokenizer_config
    from laya.common import build_model, proper_reward

    # 设备解析（单进程；附件的 DDP/nccl 分支在单机 Windows 场景不适用，略）
    if cfg.model.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available()
                              else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(cfg.model.device)
    torch.set_num_threads(cfg.model.threads)

    # tokenizer + laya 配置（长度用本框架 model 段，与推理 backend 保持一致）
    try:
        _fix_tokenizer_config(str(base_dir))
    except Exception as e:
        log.warning("_fix_tokenizer_config 跳过：%s", e)
    tok = AutoTokenizer.from_pretrained(str(Path(base_dir) / "tokenizer"))
    with open(Path(base_dir) / "rl_agent_config.json", encoding="utf-8") as f:
        laya_cfg = json.load(f)
    laya_cfg.update({"max_len": cfg.model.max_len, "head_max_len": cfg.model.head_max_len})

    # ---- 数据：预处理 → 校准集切分（从训练集中留 10%，≤ calib_max 条）----
    all_items = prepare_items(cfg, train_rows, tok, laya_cfg)
    if not all_items:
        raise ValueError("没有可训练样本（预处理后为空，检查标签列与题目 criteria）")
    order = list(range(len(all_items)))
    random.Random(cfg.train.seed_calib).shuffle(order)
    n_calib = min(cfg.train.calib_max, len(all_items) // 10)
    calib_items = [all_items[i] for i in sorted(order[:n_calib])]
    train_items = [all_items[i] for i in sorted(order[n_calib:])]
    val_items = prepare_items(cfg, val_rows, tok, laya_cfg)
    log.info("RLCD 样本：train %d / calib %d / val %d",
             len(train_items), len(calib_items), len(val_items))

    # ---- 模型：与附件一致（safetensors 严格加载 + 梯度检查点）----
    model = build_model(laya_cfg, encoder_dir=str(Path(base_dir) / "encoder"))
    weights = load_file(str(Path(base_dir) / "model.safetensors"))
    model.load_state_dict(weights, strict=True)
    model.encoder.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.head_checkpointing = True
    model.to(device)
    model.train()

    # ---- 优化器：encoder / head 分组学习率 + 余弦退火（超参来自 TrainSpec）----
    grad_accum = max(1, cfg.train.batch_size // cfg.train.micro_batch)
    epochs = cfg.train.epochs
    enc_lr = cfg.train.encoder_lr
    head_lr = cfg.train.head_lr
    enc_params = [p for n, p in model.named_parameters() if "encoder." in n]
    head_params = [p for n, p in model.named_parameters() if "encoder." not in n]
    optimizer = torch.optim.AdamW(
        [{"params": enc_params, "lr": enc_lr}, {"params": head_params, "lr": head_lr}],
        weight_decay=cfg.train.weight_decay)
    total_updates = max(1, (len(train_items) // (cfg.train.micro_batch * grad_accum)) * epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_updates, eta_min=1e-6)
    use_scaler = device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    use_autocast = use_scaler

    acc_before = _quick_accuracy(model, val_items, tok.pad_token_id, device)
    if acc_before is not None:
        log.info("验证集准确率（训练前）：%.1f%%", acc_before * 100)

    # ---- RLCD 训练循环 ----
    started = time.perf_counter()
    epoch_losses = []
    shuffle_rng = random.Random(cfg.train.seed)
    global_step = 0  # ← 新增：跨 epoch 的参数更新计数，快照命名用
    for epoch in range(epochs):
        shuffle_rng.shuffle(train_items)
        epoch_loss, n_batches, accum_step = 0.0, 0, 0
        optimizer.zero_grad(set_to_none=True)
        sigma = cfg.train.sigma_start + (cfg.train.sigma_end - cfg.train.sigma_start) \
                * (epoch / max(1, epochs - 1))
        for b_idx in range(0, len(train_items), cfg.train.micro_batch):
            chunk = train_items[b_idx:b_idx + cfg.train.micro_batch]
            if not chunk:
                continue
            batch = collate_train_batch(chunk, tok.pad_token_id)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_autocast):
                logits, act = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                                    batch["marker_pos"].to(device), batch["marker_mask"].to(device),
                                    batch["qtype"].to(device))
            logits = logits.float()
            mask = batch["marker_mask"].to(device)
            k = mask.sum(-1, keepdim=True).float()
            target = batch["target"].to(device)
            # RLCD：组内零和噪声探索 → 严格正则奖励 → 组内优势归一 → 高斯似然 REINFORCE
            eps = torch.randn((cfg.train.group_size,) + logits.shape, device=device) * sigma * mask
            eps = (eps - eps.sum(-1, keepdim=True) / k) * mask
            z = logits.detach().unsqueeze(0) + eps
            q = torch.softmax(z.masked_fill(~mask, -1e4), -1)
            with torch.no_grad():
                r = proper_reward(q, target.unsqueeze(0), batch["qtype"].to(device), mask,
                                  w_sph=cfg.train.w_sphere, w_rps=cfg.train.w_rps)
            adv = r - r.mean(0, keepdim=True)
            adv = adv / (adv.std() + 1e-6)
            logp = -(((z - logits.unsqueeze(0)) ** 2) * mask).sum(-1) / (2 * sigma ** 2)
            loss_rl = -(adv * logp).mean()

            # 模仿锚定：目标分布交叉熵（小数据上防止纯 RL 漂移）
            loss_ce = -(target * torch.log_softmax(logits.masked_fill(~mask, -1e4), -1)).sum(-1).mean()
            loss = (loss_rl + 1.0 * loss_ce) / grad_accum + 0.0 * act.sum()  # 0*act 保持辅助输出在计算图内

            scaler.scale(loss).backward()
            accum_step += 1
            if accum_step % grad_accum == 0 or (b_idx + cfg.train.micro_batch) >= len(train_items):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                epoch_loss += loss.item() * grad_accum
                n_batches += 1
                global_step += 1  # ← 新增
                if n_batches % 50 == 0:
                    log.info("Epoch %d/%d | Step %d | Loss %.4f | Reward %.3f | LR %.2e | sigma %.2f",
                             epoch + 1, epochs, n_batches, loss.item() * grad_accum,
                             r.mean().item(), scheduler.get_last_lr()[0], sigma)
                # 步级快照（--save-every-steps N；0 = 关闭）                            # ← 新增（整段）
                if cfg.train.save_every_steps and global_step % cfg.train.save_every_steps == 0:
                    snap = _save_snapshot(output_dir, model, tok, global_step, epoch + 1,
                                          cfg.train.save_total_limit)
                    log.info("步级快照：step=%d → %s", global_step, snap.name)

        epoch_losses.append(epoch_loss / max(1, n_batches))
        log.info("=== Epoch %d/%d 完成 | Avg Loss %.4f | sigma %.2f ===",
                 epoch + 1, epochs, epoch_losses[-1], sigma)

        # 轮末阶段快照：每一轮都保存（含末轮）。末轮快照与紧随其后的 final save
        # 权重相同（温度校准不改变权重），保留它是为了让快照序列完整覆盖每一轮，
        # 便于逐轮对比 / 回看训练过程。                                # ← 修改：整段替换原 if 块
        snap = _save_snapshot(output_dir, model, tok, global_step, epoch + 1,
                              cfg.train.save_total_limit,
                              extra={"total_epochs": epochs, "avg_loss": epoch_losses[-1]})
        # log.info("轮末快照：%s", snap.name)

    train_seconds = time.perf_counter() - started
    acc_after = _quick_accuracy(model, val_items, tok.pad_token_id, device)

    # ---- 温度校准（每题型一个温度，写入 rl_agent_config.json → 推理自动生效）----
    log.info("拟合训练后校准温度…")
    del optimizer, scaler, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.eval()
    calib_preds = []
    with torch.no_grad():
        for c_idx in range(0, len(calib_items), cfg.train.calib_chunk):
            c_chunk = calib_items[c_idx:c_idx + cfg.train.calib_chunk]
            cb = collate_train_batch(c_chunk, tok.pad_token_id)
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                l_sub, _ = model(cb["input_ids"].to(device), cb["attention_mask"].to(device),
                                 cb["marker_pos"].to(device), cb["marker_mask"].to(device),
                                 cb["qtype"].to(device))
            l_np = l_sub.float().cpu().numpy()
            for r_i, it in enumerate(c_chunk):
                kk = len(it["markers"])
                calib_preds.append((it["qtype"], l_np[r_i, :kk], it["target"]))

    fitted_temps = [1.2, 1.2, 1.2]
    try:
        for qt in range(3):
            sel = [(z, t) for q_type, z, t in calib_preds if q_type == qt]
            if sel:
                fitted_temps[qt] = fit_one_temp(sel)
        log.info("校准温度：%s", [round(t, 3) for t in fitted_temps])
    except Exception as e:
        log.warning("温度拟合失败，使用默认 1.2：%s", e)

    # ---- 最终落盘：结构与官方 checkpoint 一致，laya.load / LayaBackend 直接可用 ----
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sd = {kk: v.half().contiguous().cpu() for kk, v in model.state_dict().items()}
    save_file(sd, str(output_dir / "model.safetensors"))
    model.encoder.config.save_pretrained(str(output_dir / "encoder"))
    tok.save_pretrained(str(output_dir / "tokenizer"))

    laya_cfg["fine_tuned"] = True
    laya_cfg["model_name"] = f"laya-{cfg.name}"
    laya_cfg["temperature"] = fitted_temps
    laya_cfg.pop("temperature_by_options", None)
    write_json(output_dir / "rl_agent_config.json", laya_cfg)  # ← 修改：与全仓落盘口径统一
    log.info("模型已保存：%s", output_dir)

    return {
        "train_items": len(train_items),
        "calibration_items": len(calib_items),
        "eval_items": len(val_items),
        "epoch_loss": epoch_losses,
        "val_accuracy_before": acc_before,
        "val_accuracy_after": acc_after,
        "temperature": fitted_temps,
        "calibration": {"n_items": len(calib_items),
                        **{QTYPE_NAMES[i]: round(fitted_temps[i], 4) for i in range(3)}},
        "device": str(device),
        "train_seconds": round(train_seconds, 2),
    }
