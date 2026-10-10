# bio-ops-molecule

昇腾生态面向生命科学行业的垂直算子仓，构建兼顾物理规律、生物先验、计算性能和科学可解释性的自主算力底座。

## 版本配套

当前仓库已验证通过的 CANN 版本及支持的硬件平台如下：

| CANN 版本 | 发布时间 | 支持的硬件平台 | 分支 |
| --- | --- | --- | --- |
| `9.0.0` | `2026/04/30` | 昇腾 910B / 910C（A3） | master |

## 源码下载

环境准备好后，下载仓库源码，命令如下：

> 说明：若环境中已存在配套源码，**可跳过本步骤**。

```bash
git clone https://gitcode.com/cann/bio-ops-molecule.git
cd bio-ops-molecule
```

## 编译

仓库根目录的 `build.sh` 为 CI 编译入口，会遍历仓内全部算子工程执行出包编译：

```bash
bash build.sh                        # 默认以 soc=ascend910b 编译全部算子
bash build.sh --soc=ascend910_93     # 指定目标 SoC（A3/910C），支持逗号分隔多个
```

各算子工程的环境准备与详细编译指导见对应工程 README（当前：[prediction/flash_attention/README.md](prediction/flash_attention/README.md)）。

### 新增算子

`build.sh` 通过 `OPERATOR_PROJECTS` 数组登记仓内全部算子工程，每行格式为 `工程相对路径:算子列表`（算子列表以逗号分隔）：

```bash
OPERATOR_PROJECTS=(
    "prediction/flash_attention:flash_attention_score,flash_attention_score_grad"
)
```

新增算子时需同步更新该数组：

- **在已有工程下新增算子**：将算子名（snake_case，即算子目录名，与子工程 `build.sh` 的 `--ops` 参数取值一致）追加到对应工程的算子列表中；
- **新增算子工程**（含独立 `build.sh` 的目录）：在数组中追加一行 `"工程相对路径:算子列表"`。

## 目录结构

详细内容请参考[目录结构](docs/zh/context/dir_structure.md)。

## 算子说明

### FlashAttention（prediction/flash_attention）

从 [ops-transformer](https://gitcode.com/cann/ops-transformer.git) 仓库 CANN 9.0.0 配套代码（commit `8e9babb`）剥离的最小化算子工程，并应用 dPse 梯度实现补丁，包含：

- **FlashAttentionScore**（前向算子）
- **FlashAttentionScoreGrad**（反向算子，含 dPse 梯度计算）

算子 Kernel/Tiling/OpHost 实现与上游一致。构建方式、容器环境（CANN 9.0.0）与实测结果见 [prediction/flash_attention/README.md](prediction/flash_attention/README.md)。

## 贡献指南

详细内容请参考[贡献指南](CONTRIBUTING.md)。

## 安全声明

详细内容请参考[安全声明](SECURITY.md)。

## 许可证

详细内容请参考[许可证](LICENSE)。

## 所属SIG

详细内容请参考[Biomolecule Computing SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/biomolecule-computing)。

## 问题反馈

详细内容请参考[问题反馈](https://gitcode.com/cann/bio-ops-molecule/issues)。
