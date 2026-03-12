import numpy as np
import matplotlib.pyplot as plt
from tensorboard import SummaryReader
from torch.utils.tensorboard import SummaryReader

# 读取 TensorBoard 日志文件
logdir = './log/loss'
reader = SummaryReader(logdir)

# 提取标量数据
scalars = {}
for tag, value, step in reader.scalars:
    if tag not in scalars:
        scalars[tag] = []
    scalars[tag].append((step, value))

# 绘制图表
for tag, data in scalars.items():
    steps, values = zip(*data)
    plt.figure()
    plt.plot(steps, values)
    plt.title(tag)
    plt.xlabel('Step')
    plt.ylabel('Value')
    plt.savefig(f'{tag}.png')  # 保存为图片
    plt.close()