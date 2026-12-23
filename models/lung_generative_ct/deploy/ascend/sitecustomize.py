# -*- coding: utf-8 -*-
"""昇腾环境全局启动注入 (sitecustomize)。

用法: 本文件复制 (或 PYTHONPATH 指向) 昇腾环境的 site-packages 目录,
此后该环境所有 python 进程 (含 TotalSegmentator CLI、MONAI 入口)
启动即挂官方兼容层 transfer_to_npu:
    torch.cuda.is_available() / device("cuda") / .cuda()  →  透明转 NPU
第三方库零改动。非昇腾机器 (未装 torch_npu) 导入失败即静默跳过,
行为与原环境完全一致, 故也可无害地留在共享环境里。

验证 (装好后任意进程):
    python -c "import torch; print(torch.cuda.is_available())"  # True 且 nvidia-smi 无占用
    python -c "import torch; print(torch.npu.is_available())"   # True
"""

try:
    import torch_npu  # noqa: F401
    from torch_npu.contrib import transfer_to_npu  # noqa: F401
except Exception:  # 未装 torch_npu / 非昇腾卡: 普通环境, 不做任何事
    pass
