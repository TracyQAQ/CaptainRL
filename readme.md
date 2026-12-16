# CaptainRL

**CaptainRL** 是一个小样本模型微调训练框架：基于 RLCD 算法微调本地 Laya 基座模型，并内置可定制的业务策略层。

## 核心特性

| 特性             | 说明                                                         |
| ---------------- | ------------------------------------------------------------ |
| 小数据 RLCD 微调 | 百级样本即可有效训练（示例：160 条数据，验证准确率 65% → 95%）；训练集内自动切分校准集 |
| 三种题型         | 选择（Choice） / 评分（Score） / 判断（Noul），统一出题、统一解析 |
| 训练后温度校准   | 用留出的校准集拟合输出温度，统一置信度尺度，让阈值跨场景可比 |
| 阶段快照         | 每轮结束自动保存，可选步级快照；支持轮转保留或全部保留       |
| 业务策略层       | 决策规则与模型完全解耦：fail-safe 优先、非对称门槛、未知默认安全侧 |
| 严格配置校验     | pydantic `extra="forbid"` + 数值边界约束，所有配置错误在训练开始前暴露 |
| 全程可审计       | `run_manifest.json` 记录运行快照；`records.jsonl` 记录每条决策的动作、理由与得分 |
| 可复现           | 固定随机种子；解析后的完整配置随产物落盘                     |

## 目录结构

```
CaptainRL/
├── trainer/
│   ├── main.py               # CLI 入口（train / predict 子命令）
│   ├── utils.py              # 配置加载、路径解析、数据读写；QuestionSpec / normalize_label
│   ├── training/
│   │   ├── runner.py         # 训练编排：环境初始化 → 数据切分 → 调用 RLCD → 写 run manifest
│   │   └── rlcd.py           # RLCD 训练循环、快照管理、温度校准
│   ├── inference/
│   │   └── backend.py        # LayaBackend：纯本地推理封装（checkpoint 校验、计时、版本元数据）
│   ├── eval/
│   │   └── metrics.py        # 评测：@metric / @extractor 注册表 + 离线评测入口
│   └── policy/
│       ├── base.py           # Policy 协议与动态加载入口 load_policy
│       ├── ticket_policy.py       # 工单路由场景策略
│       └── credit_card_policy.py  # 信用卡意图场景策略
├── configs/                  # 场景配置（YAML）
├── data/                     # 数据集
├── trained_models/           # 训练产物
└── README.md
```

### 1. 准备数据与配置

数据集放入 `data/`，场景配置放入 `configs/`（完整示例见 `configs/ticket_router.yaml`）。

### 2. 训练

```powershell
# 必须在项目根目录、以 -m 方式启动
python -m trainer.main train --config configs/ticket_router.yaml --tag v1
```

训练运行日志样例：

```
INFO trainer: 训练 160 条 / 验证 40 条
INFO trainer: 纯本地模式，基础模型：...\laya-multilingual
INFO trainer: RLCD 样本：train 144 / calib 16 / val 40
INFO trainer: 验证集准确率（训练前）：65.0%
INFO trainer: === Epoch 5/5 完成 | Avg Loss 0.0534 | sigma 0.10 ===
INFO trainer: 校准温度：[5.031, 1.2, 1.2]
INFO trainer: 验证集准确率：65.0% → 95.0%
INFO trainer: 训练完成，manifest 已写入：trained_models\ticket_router-v1
```

### 3. 推理

```powershell
python -m trainer.main predict --help    # 查看完整参数
```

predict 会加载训练好的模型与策略，对输入逐条决策并输出 `records.jsonl`——每条记录含动作、理由与得分，可离线重放以校准阈值（无需重新训练）。

## 命令行参数

| 参数                 | 默认值                       | 说明                                                         |
| -------------------- | ---------------------------- | ------------------------------------------------------------ |
| `--config`           | `configs/ticket_router.yaml` | YAML 配置：name / questions / label_maps / display_names / data / policy_module / policy |
| `--epochs`           | 5                            | 训练轮数                                                     |
| `--batch-size`       | 16                           | 全局批大小（须为 `--micro-batch` 整数倍）                    |
| `--micro-batch`      | 8                            | 单次前向批大小                                               |
| `--seed`             | 0                            | 随机种子                                                     |
| `--encoder-lr`       | 2.5e-5                       | 编码器学习率                                                 |
| `--head-lr`          | 1e-4                         | 头学习率                                                     |
| `--limit`            | 0                            | 只取前 N 条样本（0 = 全量）                                  |
| `--save-every-steps` | 0                            | 每 N 次参数更新保存一份步级快照；0 = 只在每轮末保存          |
| `--save-total-limit` | 0                            | 最多保留的阶段快照份数（按全局步数轮转）；0 = 全部保留       |
| `--tag`              | —                            | 本次运行的标签，产物目录为 `trained_models/<name>-<tag>`     |
| `--base-model`       | —                            | 基座模型目录（须含 `rl_agent_config.json`）                  |

## 配置文件

```yaml
# configs/ticket_router.yaml（示意，完整字段以实际文件为准）
name: ticket_router                 # 模型名；产物目录 = trained_models/<name>-<tag>

data: ...                           # 训练 / 验证数据路径（相对路径按项目根解析）
questions: ...                      # 三种题型定义：选择 / 评分 / 判断
label_maps: ...                     # 标签映射
display_names: ...                  # 展示名

policy_module: trainer.policy.ticket_policy   # 策略实现（importlib 动态加载）
policy:                             # 策略阈值
  min_confidence: 0.65
```

两条纪律：

- **阈值必填**：置信度门槛、安全门槛等部署决策必须显式写进 YAML。
- **拼错键即报错**：配置模型声明了 `extra="forbid"`，任何未知键在校验阶段抛出 `extra_forbidden`。

## 训练产物

```
trained_models/ticket_router-v1/
├── encoder/  tokenizer/  model.safetensors    # 发布产物（= 末轮权重）
├── rl_agent_config.json
├── run_manifest.json                          # 运行快照（含解析后的完整配置）
├── checkpoint_step_000009/                    # 第 1 轮末快照
├── checkpoint_step_000018/                    # 第 2 轮末快照
├── ...
└── checkpoint_step_000045/                    # 末轮快照
```

快照编号是**跨轮累计的参数更新次数**（`global_step`）。每轮更新次数由数据规模决定：

```
每轮更新数 = ceil( ceil(训练样本数 / micro_batch) / (batch_size / micro_batch) )
```

## 快照与保留策略

| 用法                   | 效果                                                        |
| ---------------------- | ----------------------------------------------------------- |
| 默认（`0 / 0`）        | 每轮结束保存一份，全部保留                                  |
| `--save-every-steps 5` | 训练途中每 5 次更新额外保存一份（与轮末快照叠加）           |
| `--save-total-limit 3` | 只保留最新 3 份，旧快照轮转删除（删除动作会打日志，不静默） |

每份快照自包含权重与配置，可独立回看；末轮快照与根目录发布产物权重相同（温度校准不改变权重），保留它是为了让快照序列完整覆盖每一轮。

## 编写新业务策略

策略 = 把模型输出翻译成业务动作的纯函数层。新场景只需守住四层契约：

1. **接口契约**：类提供 `name` 属性与 `decide(raw, error=None) -> dict | None`；模块提供 `build_policy(cfg)` 入口；返回值必须可 JSON 序列化；
2. **配置契约**：Config 类用 `extra="forbid"`；阈值必填、不给代码默认值；数值边界用 `Field(ge=/gt=/le=)` 约束；
3. **decide 骨架**（顺序不可乱）：fail-safe 最先 → 严格解析兜底 → 场景特有信号（如非对称安全门槛）→ 置信度门槛 → 动作映射 → **未知默认安全侧**；
4. **分层纪律**：`decide` 是纯函数（无 I/O、无状态），返回值带可审计的 `reason` 与 `score`；行业词汇只住在场景 policy，框架层保持中立。

实现范例：`trainer/policy/ticket_policy.py`（区分度门槛 + 队列路由）、`trainer/policy/credit_card_policy.py`（非对称安全门槛 + 紧急转接）。

## License

This project is licensed under the MIT License.