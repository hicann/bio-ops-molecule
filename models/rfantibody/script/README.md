# 抗体设计流水线脚本说明

> 📖 **语言**: [中文](README.md) | [English](README_EN.md)

本目录包含抗体设计流水线的编排脚本与辅助工具,运行环境为昇腾 NPU 服务器。
流水线顺序:

```
1. RFdiffusion -> 2. ProteinMPNN -> 3. AlphaFold3
  -> 4. screen 筛选(AF3 置信度指标, --skip-screening 可跳过)
```

## 目录内容

| 文件 | 说明 |
|---|---|
| `pipeline_config.sh` | 部署路径统一配置(唯一需要按机器维护的文件) |
| `pipeline_log.sh` | 公共函数库:步骤日志(`run_logged`)、性能计时/报告、NPU 列表展开(`expand_npu_list`)、通用辅助(count/reset/require/find_helper/source_cann_env) |
| `run_full_antibody_pipeline.sh` | 全流程入口:线性串联 4 个 step,支持断点续跑 |
| `run_rfdiffusion.sh` | Step 1:RFdiffusion 抗体骨架设计(多卡分片,`--npus` x `--workers-per-npu`) |
| `run_proteinmpnn.sh` | Step 2:ProteinMPNN 序列设计 |
| `run_af3.sh` | Step 3:PDB 转 AF3 输入 JSON + AlphaFold3 多卡推理 |
| `run_screen.sh` | Step 4:AF3 置信度筛选(ranking_score/ipTM/pTM/PAE) |
| `pdb_to_af3_json.py` | ProteinMPNN 输出 PDB 转 AF3 输入 JSON |
| `screen_af3_results.py` | AF3 置信度与界面指标筛选 |
| `run_af3_batch.py` | AF3 批量双池驱动:MSA 池(CPU) + NPU 推理池,断点续跑(详见文末"AF3 批量双池工具链") |

每个 `run_*.sh` step 脚本都可独立运行(必填 `--run-dir`),自带参数解析、
断点续跑检查(产物完整则跳过,`--force` 强制重建)和耗时记录(`performance_metrics.csv`)。

## 部署配置(pipeline_config.sh)

所有机器相关路径只在这一处维护,换机器部署时只需修改该文件。
优先级(高 -> 低):

1. 脚本命令行参数(如 `--af3-db-dir`)
2. 同名环境变量(如 `export AF3_DB_DIR=...`)
3. 配置文件默认值

| 变量名 | 含义 | 默认值 |
|---|---|---|
| `MINDSPONGE_APP_DIR` | MindSPONGE applications 目录(rf_diffusion/ AlphaFold3/ proteinmpnn/ 均为上游 MindScience 自带) | `/path/to/mindscience/MindSPONGE/applications` |
| `PIPELINE_PYTHON_BIN` | 流水线 Python 解释器(rfantibody conda 环境) | `/mnt/nvme/miniconda3/envs/rfantibody/bin/python` |
| `AF3_DB_DIR` | AlphaFold3 数据库目录 | `/path/to/databases/alphafold3` |
| `AF3_MODEL_DIR` | AlphaFold3 模型权重目录 | `/path/to/weights/alphafold3` |
| `HMMER_HOME` | HMMER 安装目录(AF3 数据管道使用,取 `$HMMER_HOME/bin`) | `/usr/local` |
| `CANN_SET_ENV` | Ascend CANN 环境脚本(仅兜底:运行环境已加载 CANN 时不使用,见"注意事项") | `/usr/local/Ascend/ascend-toolkit/set_env.sh` |
| `NPUS` | 默认 NPU 列表 | `0,1` |

命令行参数与变量对应关系:`--af3-db-dir` -> `AF3_DB_DIR`,`--af3-model-dir` -> `AF3_MODEL_DIR`,
`--app-dir` -> `MINDSPONGE_APP_DIR`,`--python` -> `PIPELINE_PYTHON_BIN`。
兼容别名:`--db-dir`、`--model-dir` 仍可使用,但会打印 `[deprecated]` 提示,建议改用新名。

## 调用示例

### 1. 全流程(推荐入口)

```bash
ROOT=/path/to/models/rfantibody
APP_DIR=$ROOT/mindscience/MindSPONGE/applications

# 每次运行使用唯一目录(时间戳), 也可自行命名为有意义的标识
RUN_ID=$(date +%Y%m%d_%H%M%S)
RUN_DIR=$ROOT/runs/$RUN_ID
mkdir -p $RUN_DIR

# 示例输入(RSV 靶点 rsv_site3.pdb / 抗体框架 hu-4D5-8_Fv.pdb)取自 RFantibody 官方示例
mkdir -p $APP_DIR/rf_diffusion/examples/antibody_pdbs
wget -P $APP_DIR/rf_diffusion/examples/antibody_pdbs \
  https://raw.githubusercontent.com/RosettaCommons/RFantibody/main/scripts/examples/example_inputs/rsv_site3.pdb \
  https://raw.githubusercontent.com/RosettaCommons/RFantibody/main/scripts/examples/example_inputs/hu-4D5-8_Fv.pdb

nohup bash $APP_DIR/script/run_full_antibody_pipeline.sh \
  --run-dir $RUN_DIR \
  --num-designs 2 \
  --npus 0,1 \
  --workers-per-npu 1 \
  --target-pdb "$APP_DIR/rf_diffusion/examples/antibody_pdbs/rsv_site3.pdb" \
  --framework-pdb "$APP_DIR/rf_diffusion/examples/antibody_pdbs/hu-4D5-8_Fv.pdb" \
  --ckpt $APP_DIR/rf_diffusion/models/RFdiffusion_Ab.ckpt \
  --diffuser-t 200 \
  --hotspots "[T305,T456]" \
  --final-step 1 \
  > $RUN_DIR/run.nohup.log 2>&1 &
```

说明:

- 数据库/权重/Python 解释器/CANN 等路径均取自 `pipeline_config.sh`,无需在命令中传入;
- step4 screen 默认开启,加 `--skip-screening` 跳过;
- `--run-dir` 复用已有目录时自动断点续跑:产物完整的 step 自动跳过;
  需要强制重建某一步时,单独运行对应 step 脚本并加 `--force`;
- 某一步失败时,修正后可直接重新运行同一条命令,或单独运行对应 step 脚本。

### 2. 单独运行某个 step

```bash
# 例:单独重跑 AF3(含 JSON 转换)
bash $APP_DIR/script/run_af3.sh \
  --run-dir $RUN_DIR \
  --num-designs 2 \
  --npus 0,1,2,3 \
  --force

```

## 输出目录结构(RUN_DIR 下)

```
RUN_DIR/
├── 01_rfdiffusion/        RFdiffusion 设计 PDB(output_*.pdb + *.trb)
├── 02_proteinmpnn/        ProteinMPNN 序列设计 PDB
├── 03_af3_input_json/     AF3 输入 JSON
├── 04_af3_output/         AF3 预测结果(各 design 子目录含 ranking_scores.csv)
├── 05_screening/          AF3 置信度筛选报告(--skip-screening 时无)
│   ├── af3_screening_report.md  人读筛选报告
│   └── af3_screening_summary.csv 汇总明细
├── performance_metrics.csv 性能明细:各阶段起止时间/耗时(秒)/状态(done|skipped)
├── performance_report.txt  性能报告:调用命令 + 各阶段耗时汇总 + 总耗时
└── logs/                  各步骤日志
```

## 性能测试

脚本自动记录性能数据,无需额外操作:

- `RUN_DIR/performance_metrics.csv`:每个阶段一行,列为
  `stage,start_time,end_time,elapsed_seconds,status`;阶段包括
  `rfdiffusion`、`proteinmpnn`、`pdb_to_af3_json`、`alphafold3`、`screening`,
  由各 step 脚本自行记录;
- `RUN_DIR/performance_report.txt`:人读报告,包含完整调用命令、
  num-designs/NPU 配置、各阶段耗时表和已完成阶段总耗时;`run_full` 无论成功
  或中途失败退出时都会生成(通过 EXIT trap);
- 多卡并发:RFdiffusion 用 `--npus` × `--workers-per-npu` 控制每卡进程数;
  AF3 每张卡固定 1 个进程,JSON 文件自动轮询分片到 `--npus` 各卡;
  `--npus` 支持逗号列表或 a-b 区间写法(如 `1-6,7` 自动展开为 `1,2,3,4,5,6,7`);
- 扩展性测法:固定 `--num-designs`(如 32),分别用
  `--npus 0` / `0,1` / `0,1,2,3` / `0,1,2,3,4,5,6,7` 跑四轮,
  对比各轮 `performance_report.txt` 中的总耗时即可得到加速比。

## 注意事项

- 流水线 Python 使用 rfantibody conda 环境(见 `PIPELINE_PYTHON_BIN`);
  RFdiffusion/AF3/ProteinMPNN 依赖均在该环境中;
- CANN 环境的处理是幂等的:运行 shell 已加载 CANN(`ASCEND_TOOLKIT_HOME` 非空,
  通常由 /etc/profile 或 shell 配置提供,子进程自动继承)时直接复用,不做任何设置;
  仅在干净 shell/cron 等未加载场景下才兜底 source `pipeline_config.sh` 中的
  `CANN_SET_ENV`,无需手动传参;
- step4 screen 为纯 AF3 指标筛选;HMMER 仅 step3 AF3
  数据管道使用(`/usr/local/bin`);
- 中途失败时查看 `RUN_DIR/logs/` 下对应步骤的日志。

## AF3 批量双池工具链(MSA 池 / NPU 推理池)

面向大批量 design(数百~数千)的 AF3 运行与运维分析工具,架构为
"MSA 池(纯 CPU 进程)+ NPU 推理池(每卡 1~N 进程)",两池以
`_data.json` 文件队列衔接,支持断点续跑。

### run_af3_batch.py —— 双池批量驱动

```bash
python3 $APP_DIR/script/run_af3_batch.py \
  --input-dir  <RUN_DIR>/03_af3_input_json \   # AF3 输入 JSON(不含 MSA)
  --msa-dir    <RUN_DIR>/msa_stage \           # MSA 中间产物
  --output-dir <RUN_DIR>/04_af3_output \       # 最终推理结果
  --msa-workers 6 \                            # MSA 池并发进程数(CPU 配平:总线程<=物理核)
  --npus 0,1,2,3,4,5,6,7 \
  --workers-per-npu 1 \                        # 双池下建议 1(占用率已接近 100%)
  > <RUN_DIR>/run.nohup.log 2>&1 &
```

要点:

- MSA worker 采用**静态均分 + 批处理**:启动时把 design 轮询分给各 worker,
  每个 worker 用一个 `run_alphafold.py --input_dir` 进程顺序跑完名下全部 design
  ——同 target 的链 T 在同 worker 内命中进程级缓存(每个 worker 只真搜一次);
- 推理 worker 动态认领:哪个 design 的 `_data.json` 先就绪就先推理,自动负载均衡;
- 断点续跑:同命令重跑即续(已完成的 `_data.json`/`ranking_scores.csv` 自动跳过);
  失败任务标记隔离,`--retry-failed` 重试;`--dry-run` 只统计待办;
- 进度:`run.nohup.log` 每分钟打印 `MSA x/N 推理 y/N 失败 z`;
  结束时打印 MSA 池/推理池/端到端三个总耗时;
- **注意:MSA 为静态分配且无认领锁,不要对同一 --msa-dir 并发启动两个驱动实例**;
- 相关配置:`AlphaFold3/alphafold3/data/pipeline.py` 中的
  `_DEFAULT_JACKHMMER_N_CPU_BY_DB`(按库的 jackhmmer 线程数,
  默认 mgnify/uniprot=8、uniref90/small_bfd=2,可用
  `DataPipelineConfig.jackhmmer_n_cpu_by_db` 覆盖)。

目录产物:`msa_stage/<design>/<design>_data.json`(MSA 产物)、
`msa_stage/logs/batch_<wid>.log`(各 worker 的 MSA 日志)、
`04_af3_output/<design>/ranking_scores.csv`(推理结果)、
`04_af3_output/logs/infer_<design>_npu<k>.log`(各设计推理日志)。
