# MUSA + DPA 多仓库联合使用说明（`v1.0.0-nano`）

> 本文档面向直接使用本中间件的用户，说明 3 个仓库（**3 条路线 = 3 仓库**）如何配合、代码基线、软硬件版本、配置写法，以及最终实测结果。

---

## 一、仓库分工与代码基线（3 条路线 = 3 个仓库）

| 路线 | 仓库 | 代码基线 | 职责 |
|---|---|---|---|
| **路线 1（通用源码）** | `yangchaoss/deepmd-kit`（`master` / `v1.0.0-nano`） | `deepmodeling/deepmd-kit` `08585ee2` | 提供设备无关的 `training_engine` / `eval_graph_replay` SPI、精度与采样修复 |
| **路线 2（DPA MUSA 适配）** | `yangchaoss/deepmd-musa-ext`（`main` / `v1.0.0-nano`） | `90ccaa09` | **主入口包**：`FastNanoEngine`、多帧 C++ 融合核、`AOTI` 冻结、一键安装脚本 |
| **路线 3（MUSA 底层与算子）** | `yangchaoss/dpa-accel-replay`（`main` / `v1.0.0-nano`） | `2cbe3990` | `compile2` 缓存守卫、`eval_graph_replay`、全形状 C++ `HybridMuon` NS5，以及 `musa_ops` 的 V22 稠密邻居构建与确定性无锁 CSR 归约算子 |

> 原第 4 个仓库 `yangchaoss/dpa-accel-csr`（V22 + CSR 算子）已并入
> `yangchaoss/dpa-accel-replay`（路线 3）并归档为只读，不再是单独的安装输入。

---

## 二、软硬件环境与版本要求

| 组件 | 实测版本 / 要求 |
|---|---|
| **GPU** | 摩尔线程 MTT S5000（80 GB，单卡） |
| **软件栈** | MUSA 驱动与工具链、`PyTorch 2.9.0`、`torch_musa 2.9.0` |
| **Python 与依赖** | `Python >= 3.10`、`numpy >= 1.23`（其余随基础镜像） |
| **适用模型边界** | **DPA4C-Nano**（`channels=8`, `lmax=2`, `neuron=[96,96,96]`，`HybridMuon` + `auto:1024` + FP32）。非 Nano 模型（如 DPA4 / Mini / Air / Plus）会按 Fail-Closed 契约报错（`required`）或自动无损回退原生路径（`auto`）。 |

---

## 三、三步快速上手

### 第 1 步：一键克隆、编译并安装全部 3 个仓库
```bash
git clone -b v1.0.0-nano https://github.com/yangchaoss/deepmd-musa-ext.git
cd deepmd-musa-ext
bash scripts/install_middleware.sh \
  --workdir ./dpa-musa-stack \
  --branch-kit v1.0.0-nano \
  --branch-ext v1.0.0-nano \
  --branch-replay v1.0.0-nano \
  --verify
```
安装完成后按脚本末尾打印提示导出 `PYTHONPATH` / `LD_LIBRARY_PATH`（若跳过 `--verify`，也可手动按同样顺序 `pip install --no-deps -e` 三个仓库并执行两棵 `native/build.sh`）。

### 第 2 步：在训练配置 `input.json` 中启用加速引擎
在原有 `DPA4C-Nano` 配置的 `"training"` 段加入：
```json
"training": {
  "training_data": { "systems": ["..."], "batch_size": "auto:1024" },
  "execution_engine": "fast_nano",
  "acceleration": { "policy": "required" }
}
```
> 若希望遇到不支持的模型时自动安全回退原生，把 `"policy"` 设为 `"auto"` 即可。

### 第 3 步：运行训练、冻结与验证
```bash
# 训练（与原生 CLI 一致，显式指定 musa 设备提供者）
DP_DEVICE_PROVIDER=musa dp --pt-expt train input.json

# 冻结导出 .pt2
DP_DEVICE_PROVIDER=musa dp --pt-expt freeze -c model.ckpt.pt -o model.pt2

# 独立验证（启用图回放）
DP_DEVICE_PROVIDER=musa DP_PT_EXPT_EVAL_GRAPH_REPLAY=required dp --pt-expt test -m model.pt2 -s <test_system> -n 112
```

### 补充：一个引擎跑全系模型，且默认不需要设环境变量

装好 wheel 就会自动生效：`import deepmd` 时会加载本仓库，自动探测机器上有没有 MUSA
设备；有就绑定，没有就保持原来的设备，不需要额外开关。同时注册两个训练引擎：

- **`musa_general`（推荐，全系通用）**：`DPA4`/`DPA4C` 全家族（`Nano`、`Mini`、
  `Air`、`Plus`）共用同一个入口。每步训练开始前先判断模型属于哪一类：如果正好是
  调优过的 `DPA4C-Nano` 结构，就静默走原有的融合快路径，无需用户声明；其余 DPA
  模型走通用 MUSA 路径。遇到确实不支持的模型会明确报错并给出原因，不会悄悄算出
  错误结果。
- **`fast_nano`**：保持原样，老的 `v1.0.0-nano` 配置继续可用。新任务建议直接用
  `musa_general`，它对所有尺寸都适用。

`DP_DEVICE_PROVIDER` 仍然保留，但只是**可选覆盖**，不设也能跑：

| 取值 | 行为 |
|---|---|
| 不设（默认） | 自动探测并绑定 MUSA；没有 MUSA 就正常走原设备 |
| `musa` | 强制使用 MUSA，缺运行时会直接报错退出（便于排查环境） |
| `off` / `cpu` / `cuda` / `none` | 不做自动绑定，完全按老方式手动指定设备 |

---

## 四、总测试配置与最终结果对比

- **测试配置与路线参数**：`DPA4C-Nano`（`channels=8`, `lmax=2`, `neuron=[96,96,96]`）、DPA4C-Nano 标准测试集（`A01`，均值 `1,080 atoms/step`）、`FP32`、`batch_size="auto:1024"`（`1,080 atoms/step`）、完整原生 `HybridMuon`（17 个张量）、`dp --pt-expt train` 2,000 步（Launch-to-Checkpoint 总墙钟 & 第 801–2,000 步稳态吞吐）+ 112 帧独立 `dp --pt-expt test`。

| 平台与路线 | 稳态吞吐 (`atoms/s`) | 2,000 步总墙钟 (`s`) | 能量 RMSE (`eV/atom`) | 力 RMSE (`eV/Å`) |
|---|---:|---:|---:|---:|
| **S5000 原生基线**（`off`，微调） | `12,611` | `~170` | `6.55208e-3` | `0.190355` |
| **H20 原生基线**（微调） | `35,711` | `75.7` | `6.504e-3` | `0.188766` |
| **S5000 `v1.0.0-nano`**（`fast_nano`，微调） | **`77,195`**（**2.16× H20**） | **`55.79`** | **`6.58409e-3`**（`+0.49%` vs S5000 原生） | **`0.191045`**（`+0.36%` vs S5000 原生） |
| **S5000 `v1.0.0-nano`**（`fast_nano`，从零主干直测） | **`75,553`**（**2.12× H20**） | **`58.59`** | `2.24991e-1`（同权重原生 `0.00%`） | `1.663459`（同权重原生 `0.00%`） |
