#!/usr/bin/env python3
"""AlphaFold3 双池批量跑批：MSA 池(CPU) + 推理池(NPU)，支持断点续跑。

架构:
  输入 JSON 目录
    -> MSA 池: --msa-workers 个纯 CPU 进程
       run_alphafold.py --run_data_pipeline=true --run_inference=false
       产出 <msa_dir>/<name>/<name>_data.json
    -> 推理池: len(npus) x workers-per-npu 个 NPU 进程
       run_alphafold.py --run_data_pipeline=false --run_inference=true
       产出 <output_dir>/<name>/ranking_scores.csv
  两池同时运行, 以文件为队列衔接; NPU 进程内没有 MSA 阶段, 占用率逼近 100%。

断点续跑:
  - MSA 阶段完成判据: <msa_dir>/<name>/<name>_data.json 存在 -> 跳过
  - 推理阶段完成判据: <output_dir>/<name>/ranking_scores.csv 存在 -> 跳过
  - 任务认领: 以目录创建(mkdir)为原子锁 (<msa_dir|.output_dir>/.claims/)
  - 崩溃残留: 认领后进程死亡会留下过期认领, 超过 --stale-hours 且无产物时自动抢占;
    半成品输出目录(无 _data.json / ranking_scores.csv)会被清掉重跑,
    避免 AF3 因"目录非空"写进时间戳目录导致续跑判据失效。
  - 失败任务: 在认领目录写入 failed 标记后跳过(防止毒 JSON 反复重试),
    重跑时加 --retry-failed 清除标记。

用法示例 (6 卡 x 每 2 worker, MSA 池 6 进程):
  python3 run_af3_batch.py \
    --input-dir runs/batch3000/03_af3_input_json \
    --msa-dir   runs/batch3000/msa_stage \
    --output-dir runs/batch3000/04_af3_output \
    --msa-workers 6 --npus 0,1,2,3,4,5 --workers-per-npu 2
"""

import argparse
import datetime
import json
import os
import pathlib
import re
import shutil
import string
import subprocess
import sys
import threading
import time

POLL_SECONDS = 10
PROGRESS_SECONDS = 60


def sanitised_name(name: str) -> str:
    """与 folding_input.Input.sanitised_name() 完全一致的规则。"""
    lower_spaceless = name.lower().replace(" ", "_")
    allowed = set(string.ascii_lowercase + string.digits + "_-.")
    return "".join(c for c in lower_spaceless if c in allowed)


def _glog(msg: str) -> str:
    """生成 glog 风格日志行, 供 af3_timing_stats 的 LOG_RE 识别。

    格式: I1118 14:03:22.123456 pid=12345 run_af3_batch:1] <msg>
    (分类正则不匹配 msg 内容, 只贡献首末时间戳, 用于精确墙钟)
    """
    now = datetime.datetime.now()
    return (
        f"I{now:%m%d} {now:%H:%M:%S}.{now.microsecond:06d} "
        f"pid={os.getpid()} run_af3_batch:1] {msg}"
    )


def load_inputs(input_dir: pathlib.Path):
    """解析全部输入 JSON, 返回 [(json_path, sanitised_name, error)]。"""
    items = []
    for p in sorted(input_dir.glob("*.json")):
        try:
            with open(p, encoding="utf-8") as f:
                raw = json.load(f).get("name", "")
            items.append((p, sanitised_name(raw), None))
        except Exception as e:  # pylint: disable=broad-except
            items.append((p, "", f"parse error: {e}"))
    return items


class ClaimPool:
    """基于 mkdir 原子性的任务认领池, 带过期抢占与失败标记。"""

    def __init__(self, root: pathlib.Path, stale_hours: float):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.stale_seconds = stale_hours * 3600
        # 单进程多线程共享本池, 用锁串行化 acquire/release:
        # 过期抢占路径是 rmtree+mkdir 两步, 非原子; --stale-hours 很小时
        # 多线程并发抢占同一 key 会互相踩踏(实测会炸掉推理线程)。
        self._lock = threading.Lock()

    def _dir(self, key: str) -> pathlib.Path:
        return self.root / key

    def acquire(self, key: str) -> bool:
        """成功返回 True; 已被认领且未过期返回 False。"""
        with self._lock:
            cdir = self._dir(key)
            try:
                cdir.mkdir()
            except FileExistsError:
                if self._is_stale(cdir):
                    try:
                        shutil.rmtree(cdir)
                    except OSError:
                        return False
                    try:
                        cdir.mkdir()
                    except FileExistsError:
                        return False
                else:
                    return False
            (cdir / "owner").write_text(
                f"pid={os.getpid()} time={datetime.datetime.now().isoformat()}"
            )
            return True

    def _is_stale(self, cdir: pathlib.Path) -> bool:
        """过期判据: 持有者死活优先, 时间窗只作 owner 文件损坏时的兜底。

        教训(2026-11-18): 曾用 `age > stale_seconds` 纯时间判据, 配
        --stale-hours 0 后恒为真, worker 之间互偷正在运行的活认领,
        同一 design 5 个推理进程并发 + 产物目录被反复 rmtree, 谁也做不完。
        """
        try:
            age = time.time() - cdir.stat().st_mtime
        except OSError:
            return False
        if self.failed(cdir.name):
            return False  # 失败标记的不抢, 等 --retry-failed 清理
        owner = self._read_owner_pid(cdir)
        if owner == os.getpid():
            return False  # 本进程(含其线程)持有的必然是活任务
        if owner is None:
            # owner 文件缺失/损坏(acquire 写入前的瞬窗): 保守按时间窗兜底
            return age > max(self.stale_seconds, 1800)
        try:
            os.kill(owner, 0)  # 探活: 信号 0 不杀只查
            return False  # 持有者进程还活着: 永不抢
        except OSError:
            return True  # 持有者已死(上次崩溃残留): 立即抢占

    def _read_owner_pid(self, cdir: pathlib.Path):
        """从认领目录的 owner 文件解析持有者 pid, 解析失败返回 None。"""
        try:
            text = (cdir / "owner").read_text()
            return int(text.split("=", 1)[1].split()[0])
        except (OSError, ValueError, IndexError):
            return None

    def failed(self, key: str) -> bool:
        """失败标记独立于认领目录(认领目录会被 release 删除)。"""
        return (self.root / f"failed_{key}").exists()

    def has_failed(self, key: str) -> bool:
        return self.failed(key)

    def mark_failed(self, key: str, message: str) -> None:
        (self.root / f"failed_{key}").write_text(message)

    def release(self, key: str) -> None:
        shutil.rmtree(self._dir(key), ignore_errors=True)

    def retry_failed(self) -> int:
        """清除所有 failed 标记, 返回清除个数。"""
        n = 0
        for f in self.root.glob("failed_*"):
            f.unlink()
            n += 1
        return n


class BatchRunner:
    def __init__(self, args):
        self.args = args
        self.input_dir = pathlib.Path(args.input_dir).resolve()
        self.msa_dir = pathlib.Path(args.msa_dir).resolve()
        self.output_dir = pathlib.Path(args.output_dir).resolve()
        for d in (self.msa_dir, self.output_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.msa_claims = ClaimPool(self.msa_dir / ".claims", args.stale_hours)
        self.infer_claims = ClaimPool(self.output_dir / ".claims", args.stale_hours)
        self.log_dir = self.output_dir / "logs"
        self.log_dir.mkdir(exist_ok=True)
        self.msa_log_dir = self.msa_dir / "logs"
        self.msa_log_dir.mkdir(exist_ok=True)

        self.items = load_inputs(self.input_dir)
        self.bad_inputs = [(p, e) for p, _, e in self.items if e]
        self.by_name = {}  # name -> json_path
        name_counts = {}
        for p, name, err in self.items:
            if not err:
                name_counts[name] = name_counts.get(name, 0) + 1
                self.by_name[name] = p
        self.dup_names = {n: c for n, c in name_counts.items() if c > 1}
        self.n_names = len(self.by_name)
        self.msa_done = 0
        self.infer_done = 0
        self.failures = []
        self.lock = threading.Lock()
        self.threads = []
        self.msa_threads = []
        # 已写入"运行分隔头"的日志文件(追加模式下, 每个文件每次运行只写一次)
        self._sep_written = set()
        self.af3_dir = pathlib.Path(args.app_dir).resolve() / "AlphaFold3"
        self.python = args.python
        # 两池墙钟: [首次启动时间, 最后结束时间] (time.time 浮点秒)
        self.pool_ts = {"msa": [None, None], "infer": [None, None]}

    def _mark_pool(self, pool: str, idx: int):
        """记录池的最早启动/最晚结束时刻。"""
        now = time.time()
        with self.lock:
            slot = self.pool_ts[pool][idx]
            if slot is None or (idx == 0 and now < slot) or (idx == 1 and now > slot):
                self.pool_ts[pool][idx] = now

    # ---------- 公共小工具 ----------

    def _child_env_cmd(self, extra_env: dict, cmd: list) -> str:
        """bash -c 包装: 先 source CANN, 再 exec 真正命令(继承信号)。

        注意 PYTHONPATH 必须以 "$PYTHONPATH"(子 shell 内展开)收尾:
        set_env.sh 会把 CANN 的 tbe 等路径追加进 PYTHONPATH, 若此处用
        父进程的环境值覆盖会把它们冲掉, 导致 GE 初始化失败(No module tbe)。
        """
        # af3_dir = .../mindscience/MindSPONGE/applications/AlphaFold3
        # mindscience 包根在其上两级, 与 run_af3.sh 的 $APP_DIR/../.. 一致
        mindscience_root = self.af3_dir.parent.parent.parent
        py_path = f"{self.af3_dir}:{mindscience_root}"
        exports = " ".join(f'{k}="{v}"' for k, v in extra_env.items())
        inner = (
            f'export PATH="/usr/local/bin:$PATH";'
            f'export PYTHONPATH="{py_path}:$PYTHONPATH";'
            f"export PYTHONNOUSERSITE=1;"
            f"{exports} exec " + " ".join(f'"{c}"' for c in cmd)
        )
        return (
            f"source {self.args.cann_set_env} >/dev/null 2>&1; "
            f'cd "{self.af3_dir}"; {inner}'
        )

    def _run_job(self, cmd: list, extra_env: dict, log_path: pathlib.Path):
        full = self._child_env_cmd(extra_env, cmd)
        # 追加模式: 断点续跑时保留上次日志(旧版 'w' 每次截断, 上次运行的
        # 耗时数据与排障线索会全部丢失)。每个日志文件每次运行写一次分隔头,
        # af3_timing_stats / af3_card_timeline 的正则不匹配该行, 不影响解析。
        with open(log_path, "a") as log:
            if log_path not in self._sep_written:
                log.write(
                    f"\n===== run pid={os.getpid()} "
                    f"start={datetime.datetime.now():%F %T} =====\n"
                )
                # 必须先冲刷: 子进程直接经 fd 追加输出, 不冲刷的话分隔头
                # 会滞留在本进程缓冲区(顺序错乱, 且进程被杀时直接丢失)
                log.flush()
                self._sep_written.add(log_path)
            # glog 风格起止标记: 子进程的主体耗时行是纯 print、无时间戳,
            # 首末时间戳算法会把墙钟截短成启动阶段(实测 5s vs 真实 213s)。
            # 包装层精确掌握子进程起止(即使子进程被杀, subprocess.run 也会
            # 返回并补写 job_end), 让 af3_timing_stats 的墙钟无需 mtime 兜底。
            log.write(_glog("job_start") + "\n")
            log.flush()
            t0 = time.time()
            ret = subprocess.run(
                ["bash", "-c", full], stdout=log, stderr=log
            ).returncode
            log.write(
                _glog(f"job_end ret={ret} elapsed_s={time.time() - t0:.1f}") + "\n"
            )
            log.flush()
        return ret

    def _mark(self, attr, delta):
        with self.lock:
            setattr(self, attr, getattr(self, attr) + delta)

    def _add_failure(self, stage, name, msg):
        with self.lock:
            self.failures.append((stage, name, msg))

    # ---------- 阶段 1: MSA 池 ----------

    def msa_output(self, name):
        return self.msa_dir / name / f"{name}_data.json"

    def stage1_pending(self):
        return [
            n
            for n, p in self.by_name.items()
            if not self.msa_output(n).exists()
            and not self.msa_claims.has_failed(f"msa_{n}")
        ]

    def msa_worker(self, wid):
        """静态均分: 启动时把 design 轮询分给各 worker, 每个 worker 用一个进程
        (--input_dir 模式)顺序跑完名下全部 design。

        这样同 target 的链 T 在同 worker 的第 2 个 design 起全部命中进程内
        缓存(逐 design 起进程则缓存永远失效), import/模型加载也只付一次;
        run_af3.sh 的静态分片 + 动态认领的续跑粒度在此合二为一。
        """
        all_names = sorted(self.by_name)
        names = [n for i, n in enumerate(all_names) if i % self.args.msa_workers == wid]
        pending = [n for n in names if not self.msa_output(n).exists()]
        if not pending:
            return  # 断点续跑: 名下 design 已全部产出 _data.json

        env = {
            "ASCEND_RT_VISIBLE_DEVICES": str(
                wid % max(1, len(self.args.npus.split(",")))
            )
        }
        bdir = self.msa_dir / f"batch_{wid}"
        # 断点续跑: 先清空上次残留的 batch 目录。若保留旧软链(上次已完成
        # design 的链接), inner AF3 的 --input_dir 模式会把已完成 design 整个
        # 重做(约 ~8min/个, 且往 <name>/<timestamp>/ 写时间戳子目录), 纯浪费;
        # 清空后本目录只含本轮 pending 的软链。
        if bdir.exists():
            shutil.rmtree(bdir, ignore_errors=True)
        os.makedirs(bdir, exist_ok=True)

        # 清理崩溃残留的半成品目录(防 AF3 写时间戳目录), 建本批软链
        for n in pending:
            out_sub = self.msa_dir / n
            if out_sub.exists():
                shutil.rmtree(out_sub)
            lnk = bdir / (n + ".json")
            if lnk.is_symlink() or lnk.exists():
                lnk.unlink()
            os.symlink(str(self.by_name[n]), str(lnk))

        log = self.msa_log_dir / f"batch_{wid}.log"
        cmd = [
            self.python,
            str(self.af3_dir / "run_alphafold.py"),
            f"--input_dir={bdir}",
            f"--output_dir={self.msa_dir}",
            "--run_data_pipeline=true",
            "--run_inference=false",
            f"--db_dir={self.args.db_dir}",
            f"--buckets={self.args.buckets}",
        ]
        self._mark_pool("msa", 0)
        self._run_job(cmd, env, log)

        # 逐 design 校验; 批内未完成的逐 design 重试一次(保留失败隔离)
        for n in pending:
            if self.msa_output(n).exists():
                self._mark("msa_done", 1)
                continue
            rlog = self.msa_log_dir / f"{n}.log"
            cmd1 = [
                self.python,
                str(self.af3_dir / "run_alphafold.py"),
                f"--json_path={self.by_name[n]}",
                f"--output_dir={self.msa_dir}",
                "--run_data_pipeline=true",
                "--run_inference=false",
                f"--db_dir={self.args.db_dir}",
                f"--buckets={self.args.buckets}",
            ]
            ret = self._run_job(cmd1, env, rlog)
            if ret == 0 and self.msa_output(n).exists():
                self._mark("msa_done", 1)
            else:
                tail = rlog.read_text(errors="replace")[-400:]
                self.msa_claims.mark_failed(f"msa_{n}", tail)
                self._add_failure("msa", n, f"exit={ret}")
        shutil.rmtree(bdir, ignore_errors=True)
        self._mark_pool("msa", 1)

    # ---------- 阶段 2: NPU 推理池 ----------

    def infer_output(self, name):
        return self.output_dir / name / "ranking_scores.csv"

    def stage2_scan(self):
        """扫描已就绪且未完成、未认领、未失败的 design。"""
        ready = []
        for data_json in sorted(self.msa_dir.glob("*/*_data.json")):
            name = data_json.parent.name
            if self.infer_output(name).exists():
                continue
            if self.infer_claims.has_failed(f"infer_{name}"):
                continue
            ready.append((name, data_json))
        return ready

    def stage2_all_settled(self):
        """阶段 1 全部落定且阶段 2 无待办, 才允许推理 worker 退出。"""
        if any(t.is_alive() for t in self.msa_threads):
            return False
        return not self.stage2_scan()

    def infer_worker(self, wid, npu):
        while True:
            ready = self.stage2_scan()
            claimed_any = False
            for name, data_json in ready:
                if not self.infer_claims.acquire(f"infer_{name}"):
                    continue
                claimed_any = True
                try:
                    if self.infer_output(name).exists():
                        continue
                    out_sub = self.output_dir / name
                    if out_sub.exists():
                        # ignore_errors: 多年不遇的并发窗口里目录可能已被
                        # 上一轮残留清理删掉, 幂等删除即可
                        shutil.rmtree(out_sub, ignore_errors=True)
                    log = self.log_dir / f"infer_{name}_npu{npu}.log"
                    cmd = [
                        self.python,
                        str(self.af3_dir / "run_alphafold.py"),
                        f"--json_path={data_json}",
                        f"--output_dir={self.output_dir}",
                        "--run_data_pipeline=false",
                        "--run_inference=true",
                        f"--model_dir={self.args.model_dir}",
                        f"--buckets={self.args.buckets}",
                    ]
                    env = {"ASCEND_RT_VISIBLE_DEVICES": str(npu), "DEVICE_ID": "0"}
                    self._mark_pool("infer", 0)
                    ret = self._run_job(cmd, env, log)
                    if ret == 0 and self.infer_output(name).exists():
                        self._mark("infer_done", 1)
                    else:
                        tail = log.read_text(errors="replace")[-400:]
                        self.infer_claims.mark_failed(f"infer_{name}", tail)
                        self._add_failure("infer", name, f"exit={ret}")
                finally:
                    self.infer_claims.release(f"infer_{name}")
            if not claimed_any and self.stage2_all_settled():
                self._mark_pool("infer", 1)
                return
            time.sleep(POLL_SECONDS)

    # ---------- 主流程 ----------

    def progress_loop(self):
        total = self.n_names
        start = time.time()
        while any(t.is_alive() for t in self.threads):
            with self.lock:
                f = len(self.failures)
            # 实时按产物落盘计数(批处理进程内部无逐 design 计数事件)
            m = sum(1 for n in self.by_name if self.msa_output(n).exists())
            i = sum(1 for n in self.by_name if self.infer_output(n).exists())
            print(
                f"[{datetime.datetime.now():%H:%M:%S}] "
                f"MSA {m}/{total}  推理 {i}/{total}  失败 {f}  "
                f"已运行 {(time.time() - start) / 60:.1f} min",
                flush=True,
            )
            time.sleep(PROGRESS_SECONDS)

    def run(self):
        if self.bad_inputs:
            for p, e in self.bad_inputs:
                print(f"[输入错误] {p}: {e}", file=sys.stderr)
        if self.dup_names:
            print(f"[警告] name 冲突(后者覆盖前者): {self.dup_names}", file=sys.stderr)
        if self.args.retry_failed:
            n1 = self.msa_claims.retry_failed()
            n2 = self.infer_claims.retry_failed()
            print(f"已清除失败标记: MSA {n1} 个, 推理 {n2} 个")
        if self.args.dry_run:
            print(f"共 {len(self.items)} 个输入 / {self.n_names} 个有效 design")
            print(f"MSA 待做: {len(self.stage1_pending())}")
            print(f"推理待做: {len(self.stage2_scan())}")
            return 0

        start = time.time()
        self.threads = []
        for i in range(self.args.msa_workers):
            t = threading.Thread(
                target=self.msa_worker, args=(i,), daemon=True, name=f"msa-{i}"
            )
            self.threads.append(t)
            self.msa_threads.append(t)
        for npu in self.args.npus.split(","):
            for slot in range(self.args.workers_per_npu):
                t = threading.Thread(
                    target=self.infer_worker,
                    args=(slot, int(npu)),
                    daemon=True,
                    name=f"infer-npu{npu}-{slot}",
                )
                self.threads.append(t)
        for t in self.threads:
            t.start()
        self.progress_loop()
        for t in self.threads:
            t.join()

        elapsed = (time.time() - start) / 60
        m = sum(1 for n in self.by_name if self.msa_output(n).exists())
        i = sum(1 for n in self.by_name if self.infer_output(n).exists())
        print(
            f"\n===== 完成: MSA {m}/{self.n_names}, "
            f"推理 {i}/{self.n_names}, "
            f"失败 {len(self.failures)}, 耗时 {elapsed:.1f} min ====="
        )

        def _pool_wall(key):
            s, e = self.pool_ts[key]
            if not (s and e):
                return "n/a（该池无任务）"
            t0 = datetime.datetime.fromtimestamp(s)
            t1 = datetime.datetime.fromtimestamp(e)
            return (
                f"{(t1 - t0).total_seconds() / 60:.1f} min "
                f"({t0:%H:%M:%S} -> {t1:%H:%M:%S})"
            )

        print(f"  MSA  池总耗时: {_pool_wall('msa')}")
        print(f"  推理 池总耗时: {_pool_wall('infer')}")
        print(
            f"  端到端总耗时  : {elapsed:.1f} min（两池重叠执行, 端到端 ≠ MSA + 推理）"
        )
        if self.failures:
            for stage, name, msg in self.failures[:20]:
                print(f"  [失败] {stage} {name}: {msg}")
            print("重跑本脚本 + --retry-failed 可重试失败任务。")
            return 1
        return 0


def _load_pipeline_config():
    """读取同目录 pipeline_config.sh 的部署变量, 作为本工具路径参数的默认值。

    子 shell source 配置后 env 导出; 继承当前环境, 故用户已 export 的同名
    变量优先于配置文件默认值(pipeline_config 的 := 语义)。
    仅挑白名单键, 规避 env 输出中多行值的解析问题。
    """
    cfg_path = pathlib.Path(__file__).resolve().parent / "pipeline_config.sh"
    if not cfg_path.is_file():
        return {}
    keys = (
        "MINDSPONGE_APP_DIR",
        "AF3_DB_DIR",
        "AF3_MODEL_DIR",
        "PIPELINE_PYTHON_BIN",
        "CANN_SET_ENV",
    )
    try:
        # set -a: 即使 config 文件自身未写 set -a(旧版配置), 也强制导出供 env 读取
        proc = subprocess.run(
            ["bash", "-c", f'set -a; source "{cfg_path}" >/dev/null 2>&1 && env'],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return {}
    out = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if k in keys:
                out[k] = v
    return out


def _expand_npu_list(npus: str) -> str:
    """展开 NPU 区间: '1-6,7' -> '1,2,3,4,5,6,7' (与 pipeline_utils.sh 的 expand_npu_list 同义)"""
    out = []
    for tok in npus.split(","):
        tok = tok.strip()
        if not tok:
            continue
        m = re.fullmatch(r"(\d+)-(\d+)", tok)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if a > b:
                raise ValueError(f"NPU 区间 {tok} 起点大于终点")
            out.extend(str(i) for i in range(a, b + 1))
        elif tok.isdigit():
            out.append(tok)
        else:
            raise ValueError(f"无效 NPU 编号 '{tok}' (支持逗号分隔或 a-b 区间)")
    if not out:
        raise ValueError("NPU 列表为空")
    return ",".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument(
        "--input-dir", required=True, help="AF3 输入 JSON 目录 (原始, 不含 MSA)"
    )
    ap.add_argument(
        "--msa-dir",
        required=True,
        help="MSA 阶段中间产物目录 (<name>/<name>_data.json)",
    )
    ap.add_argument(
        "--output-dir",
        required=True,
        help="最终 AF3 输出目录 (<name>/ranking_scores.csv)",
    )
    ap.add_argument(
        "--msa-workers",
        type=int,
        default=6,
        help="MSA 池并发进程数, 建议约 CPU 核数/30 (默认 6)",
    )
    ap.add_argument(
        "--npus",
        default="0,1,2,3,4,5",
        help="昇腾卡号列表, 逗号分隔或 a-b 区间如 1-6,7 (默认 0,1,2,3,4,5)",
    )
    ap.add_argument(
        "--workers-per-npu", type=int, default=2, help="每卡推理 worker 数 (默认 2)"
    )
    _cfg = _load_pipeline_config()
    ap.add_argument(
        "--db-dir",
        default=_cfg.get("AF3_DB_DIR"),
        help="AF3 数据库目录 (必填: pipeline_config.sh 的 AF3_DB_DIR, 无隐式默认)",
    )
    ap.add_argument(
        "--model-dir",
        default=_cfg.get("AF3_MODEL_DIR"),
        help="AF3 权重目录 (必填: pipeline_config.sh 的 AF3_MODEL_DIR, 无隐式默认)",
    )
    ap.add_argument("--buckets", default="256")
    ap.add_argument(
        "--app-dir",
        default=_cfg.get("MINDSPONGE_APP_DIR"),
        help="MindSPONGE applications 目录 (定位 run_alphafold.py; 必填: pipeline_config.sh 的 MINDSPONGE_APP_DIR)",
    )
    ap.add_argument(
        "--python",
        default=_cfg.get("PIPELINE_PYTHON_BIN"),
        help="执行 run_alphafold.py 的解释器 (必填: pipeline_config.sh 的 PIPELINE_PYTHON_BIN)",
    )
    ap.add_argument(
        "--cann-set-env",
        default=_cfg.get("CANN_SET_ENV"),
        help="子进程 source 的 CANN 环境脚本 (必填: pipeline_config.sh 的 CANN_SET_ENV)",
    )
    ap.add_argument(
        "--stale-hours",
        type=float,
        default=2.0,
        help="认领过期抢占阈值(小时), 崩溃恢复用",
    )
    ap.add_argument(
        "--retry-failed", action="store_true", help="清除失败标记, 重试失败任务"
    )
    ap.add_argument("--dry-run", action="store_true", help="只统计待办, 不执行")
    args = ap.parse_args()
    try:
        args.npus = _expand_npu_list(args.npus)
    except ValueError as e:
        ap.error(str(e))
    # 部署路径无隐式默认: 必须来自 pipeline_config.sh 或显式传参;
    # 缺失或不存在启动即报错, 不带病运行(此前占位路径会跑到中途才炸)
    for _arg, _key in (
        ("db_dir", "AF3_DB_DIR"),
        ("model_dir", "AF3_MODEL_DIR"),
        ("app_dir", "MINDSPONGE_APP_DIR"),
        ("python", "PIPELINE_PYTHON_BIN"),
        ("cann_set_env", "CANN_SET_ENV"),
    ):
        if not getattr(args, _arg):
            ap.error(
                f"{_arg.replace('_', '-')} 未设置: 请在 pipeline_config.sh 配置 {_key} 或显式传参"
            )
    for _arg in ("db_dir", "model_dir", "app_dir"):
        _path = getattr(args, _arg)
        if not os.path.isdir(_path):
            ap.error(f"{_arg.replace('_', '-')} 路径不存在: {_path}")
    if not os.path.isfile(args.python):
        ap.error(f"--python 解释器不存在: {args.python}")
    if not os.path.isfile(args.cann_set_env):
        # 与 pipeline_utils.sh 的 source_cann_env 同语义: 文件缺失仅告警(运行环境可能已加载 CANN)
        print(
            f"[warn] CANN set_env 不存在, 子进程将不 source(需运行环境已加载 CANN): {args.cann_set_env}",
            file=sys.stderr,
        )
    sys.exit(BatchRunner(args).run())


if __name__ == "__main__":
    main()
