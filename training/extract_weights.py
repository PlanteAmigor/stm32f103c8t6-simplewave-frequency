"""
模型权重导出: PyTorch → C 头文件 (频率回归模型)
输出: stm32f1-frequency/Core/Inc/model/weights.h
"""
import numpy as np
import torch, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from model import FreqRegressor

model = FreqRegressor()
model.load_state_dict(torch.load(
    os.path.join(os.path.dirname(__file__), "checkpoints", "best.pt"),
    map_location="cpu",
    weights_only=True))
model.eval()

state = model.state_dict()
print("Layers:")
for name, tensor in state.items():
    print(f"  {name:40s} {str(tensor.shape):20s}")

output_file = "/home/amigor/AItrain/mcuai/stm32f1-frequency/Core/Inc/model/weights.h"

with open(output_file, "w") as f:
    f.write("// Auto-generated weights from PyTorch freq-model\n")
    f.write("// Source: freq-model/extract_weights.py\n")
    f.write("// Model:  FreqRegressor (1,171 params)\n")
    f.write("#ifndef WEIGHTS_H\n#define WEIGHTS_H\n\n")
    f.write("#include <stdint.h>\n\n")

    param_count = 0
    for name, tensor in state.items():
        arr = tensor.numpy().flatten()
        cname = name.replace(".", "_")
        param_count += len(arr)
        f.write(f"// {name} shape={list(tensor.shape)}\n")
        f.write(f"static const float {cname}[{len(arr)}] = {{\n")
        for i in range(0, len(arr), 8):
            chunk = arr[i:i+8]
            line = ", ".join(f"{v:.8f}f" for v in chunk)
            if i + 8 < len(arr):
                f.write(f"  {line},\n")
            else:
                f.write(f"  {line}\n")
        f.write("};\n\n")

    f.write("#endif // WEIGHTS_H\n")

size = os.path.getsize(output_file)
print(f"\nWeights header: {size/1024:.1f} KB")
print(f"Total parameters: {param_count:,}")
