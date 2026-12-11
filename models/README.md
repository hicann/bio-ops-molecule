# models

该目录用于存放行业模型与模型适配示例。

模型总清单（含 AI4Science 社区生命科学模型索引）见 [MODEL_LIST.md](MODEL_LIST.md)。

每个模型一个子目录，命名采用 snake_case（模型名小写、数字与下划线），目录组织参考 [cann-recipes-infer](https://gitcode.com/cann/cann-recipes-infer) 的 `models/<model>/` 结构：

```
models/
└── <model>/                 # 行业模型适配示例（snake_case）
    ├── README.md            # 模型说明：来源、依赖、运行方法与验证结果
    ├── requirements.txt     # Python 依赖
    └── ...                  # 模型代码 / 调用脚本 / 配置
```

新增模型时：

- 子目录名与模型名一致（snake_case，仅小写字母、数字、下划线）；
- README 需写明运行环境依赖和复现步骤；如使用了仓内算子，需注明对应算子工程（如 `prediction/flash_attention`）；
- 模型权重等大文件不入仓，README 中给出获取方式；
- 本目录不参与根 `build.sh` 的算子出包编译。
