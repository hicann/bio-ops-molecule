# bio-ops-molecule

昇腾生态面向生命科学行业的垂直算子仓，构建兼顾物理规律、生物先验、计算性能和科学可解释性的自主算力底座。

## 目录结构

详细内容请参考[目录结构](docs/zh/context/dir_structure.md)。

## 算子说明

### FlashAttention（prediction/flash_attention）

从 [ops-transformer_dpse](https://gitcode.com/Ascend-SACT/ops-transformer_dpse.git) 仓库 `fag_dpse` 分支剥离的最小化算子工程，包含：

- **FlashAttentionScore**（前向算子）
- **FlashAttentionScoreGrad**（反向算子，含 dPse 梯度计算）

算子 Kernel/Tiling/OpHost 实现与原分支一致。构建方式、容器环境（CANN 8.3.RC1）、opbase 依赖与实测结果见 [prediction/flash_attention/README.md](prediction/flash_attention/README.md)。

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
