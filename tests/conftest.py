"""离线测试夹具：不依赖外部行情数据源。"""

import torch

# 本机 torch CPU 的 oneDNN 后端在 pytest 进程中执行部分算子会报
# "could not create a primitive"；仅测试环境关闭该后端。
torch.backends.mkldnn.enabled = False
