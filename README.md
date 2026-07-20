# STM32F103C8T6 Frequency Regression

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

**English** · [中文](#chinese)

---

<a id="english"></a>

## Overview

Hand-written neural network inference engine for **real-time frequency measurement** on **STM32F103C8T6** (Cortex-M3, 72MHz, 20KB RAM, 64KB Flash). It estimates the frequency of ADC-sampled analog signals (10kHz–100kHz) using a Conv1D regression model — no TFLite Micro needed.

The 837-parameter model (Conv1D + FC) was trained with PyTorch on mixed waveform data using peak normalization, weights extracted as C static arrays.

**Live serial output** (115200 baud):
```
45321    ← ~45kHz measured
```

## Features

- **ADC DMA continuous mode** @ ~600kHz sample rate (7.5 cycle sampling)
- **180-sample frame** (300µs window)
- **Real-time inference** @ ~3.3kHz frame rate
- **Frequency regression** (10kHz–100kHz, log-space output)
- **5 waveform types** handled implicitly (sine / square / sawtooth / triangle)
- **Serial output** at 115200 baud
- **Total RAM**: ~12KB (incl. HAL, DMA, inference buffers)
- **Total Flash**: ~22KB (incl. model weights)

## Hardware Requirements

| Component | Model |
|-----------|-------|
| MCU | STM32F103C8T6 / CB (tested on 128KB Flash variant) |
| ADC | On-chip 12-bit SAR, VREF+=3.3V |
| Debugger | ST-Link / WCH-Link |
| Serial | USB-to-UART (e.g. CH340) @ 115200 baud |
| Signal Gen | Function generator for testing |

## Quick Start

### Build & Flash

```bash
# Prerequisites: arm-none-eabi-gcc, CMake, OpenOCD
cd stm32f1-frequency
cmake -S . -B build \
  -DCMAKE_TOOLCHAIN_FILE=cmake/gcc-arm-none-eabi.cmake
make -C build -j$(nproc)

# Flash with OpenOCD
openocd -s /path/to/openocd/tcl \
  -f interface/stlink.cfg \
  -f target/stm32f1x.cfg \
  -c "program build/stm32f1_freq.elf verify reset exit"
```

### Monitor Output

```bash
cat /dev/ttyACM0
# Output:
# 45321
# 44987
# 45214
# ...
```

## Model Architecture

| Layer | Type | In→Out | Kernel | Output Shape |
|-------|------|--------|--------|-------------|
| Conv1 | Conv1D+BN+ReLU | 1→6 | 3 | (6, 180) |
| Pool1 | MaxPool/2 | – | 2 | (6, 90) |
| Conv2 | Conv1D+BN+ReLU | 6→10 | 3 | (10, 90) |
| Pool2 | MaxPool/2 | – | 2 | (10, 45) |
| Conv3 | Conv1D+BN+ReLU | 10→14 | 3 | (14, 45) |
| Pool3 | AdaptiveAvgPool | – | – | (14, 1) |
| FC1 | Linear+ReLU | 14→8 | – | 8 |
| FC2 | Linear | 8→1 | – | 1 |

- **Total parameters**: 837
- **FP32 weight size**: 14.2 KB (stored in Flash)
- **Input normalization**: Peak normalization (amplitude-invariant)

## Training Pipeline

Located in `training/`:

```bash
cd training
python train.py          # Generate data, train model
python test.py           # Test on frequency grid
python extract_weights.py # Export weights to Core/Inc/model/weights.h
```

See [training/README.md](training/README.md) for details.

## Performance

| Condition | MAE (Hz) | Notes |
|-----------|:--------:|-------|
| Synthetic validation | ~480 | Clean synthetic data, peak normalization |
| Random freq test | ~420 | 30 random frequencies × 5 amplitudes × 5 waveforms |
| AI vs FFT comparison | 420 vs 1122 | AI outperforms FFT on non-grid frequencies |
| **Real HW (45.8kHz, dupont)** | **~1-2kHz** | Breadboard, dupont wires, real noise |
| **Real HW (SMA)** | **TBD** | Expect ~500-700Hz with shielded cable |

Tested on synthetic validation set (40,000 samples, σ=7mV noise, FS=600kHz).

## Why Hand-Written C?

TFLite Micro's interpreter + arena takes ~8–12KB RAM. For a 1,171-parameter model on a 20KB RAM MCU, that overhead is unacceptable. Hand-written C uses exactly the buffers needed (~9KB), leaving room for HAL drivers and stack.

## License

[GNU General Public License v3](LICENSE)

---

<a id="chinese"></a>

## 概述

在 **STM32F103C8T6**（Cortex-M3, 72MHz, 20KB RAM, 64KB Flash）上运行的手写神经网络**实时频率测量**引擎。对 ADC 采样的模拟信号（10kHz–100kHz）进行频率估计——全程无需 TFLite Micro。

1,171 参数的 Conv1D + FC 频率回归模型由 PyTorch 训练，权重导出为 C 静态数组。

**实机串口输出**（115200 波特率）：
```
45321    ← 约 45kHz
```

## 功能特性

- **ADC DMA 连续模式** @ ~600kHz 采样率（7.5 周期）
- **180 点采样帧**（300µs 窗口）
- **实时推理** @ ~3.3kHz 帧率
- **频率回归**（10kHz–100kHz，对数空间输出）
- **隐式兼容 5 种波形**（正弦/方波/锯齿波/三角波）
- **串口输出** @ 115200 波特率
- **RAM 占用**: ~12KB（含 HAL、DMA、推理缓冲区）
- **Flash 占用**: ~22KB（含模型权重）

## 硬件需求

| 组件 | 型号 |
|------|------|
| MCU | STM32F103C8T6 / CB（已在 128KB Flash 版本上测试） |
| ADC | 内置 12-bit SAR, VREF+=3.3V |
| 调试器 | ST-Link / WCH-Link |
| 串口 | USB 转 UART（如 CH340）@ 115200 |
| 信号源 | 函数发生器用于测试 |

## 快速开始

### 编译与刷写

```bash
# 前置条件: arm-none-eabi-gcc, CMake, OpenOCD
cd stm32f1-frequency
cmake -S . -B build \
  -DCMAKE_TOOLCHAIN_FILE=cmake/gcc-arm-none-eabi.cmake
make -C build -j$(nproc)

# 使用 OpenOCD 刷写
openocd -s /path/to/openocd/tcl \
  -f interface/stlink.cfg \
  -f target/stm32f1x.cfg \
  -c "program build/stm32f1_freq.elf verify reset exit"
```

### 查看输出

```bash
cat /dev/ttyACM0
# 输出:
# 45321
# 44987
# 45214
# ...
```

## 模型架构

| 层 | 类型 | 输入→输出 | 核大小 | 输出尺寸 |
|----|------|-----------|--------|---------|
| Conv1 | Conv1D+BN+ReLU | 1→6 | 3 | (6, 180) |
| Pool1 | MaxPool/2 | – | 2 | (6, 90) |
| Conv2 | Conv1D+BN+ReLU | 6→10 | 3 | (10, 90) |
| Pool2 | MaxPool/2 | – | 2 | (10, 45) |
| Conv3 | Conv1D+BN+ReLU | 10→14 | 3 | (14, 45) |
| Pool3 | AdaptiveAvgPool | – | – | (14, 1) |
| FC1 | Linear+ReLU | 14→8 | – | 8 |
| FC2 | Linear | 8→1 | – | 1 |

- **参数量**: 837
- **FP32 权重大小**: 14.2 KB（存储在 Flash）
- **输入归一化**: 峰值归一化（幅值无关）

## 训练流程

位于 `training/` 目录：

```bash
cd training
python train.py           # 生成数据并训练
python test.py            # 网格频率测试
python extract_weights.py # 导出权重到 Core/Inc/model/weights.h
```

## 性能指标

| 条件 | MAE (Hz) | 说明 |
|------|:--------:|------|
| 合成数据验证 | ~480 | 纯净合成数据，峰值归一化 |
| 随机频率测试 | ~420 | 30 随机频率 × 5 幅度 × 5 波形 |
| AI vs FFT 对比 | 420 vs 1122 | AI 在非格点频率上优于 FFT |
| **实测 (45.8kHz, 杜邦线)** | **~1-2kHz** | 面包板、杜邦线、真实噪声环境 |
| **实测 (SMA 同轴)** | **待测** | 预期 ~500-700Hz |

基于 40,000 样本验证集测试（σ=7mV 高斯噪声，FS=600kHz）。

## 为什么用手写 C 推理？

TFLite Micro 的解释器 + Arena 占用约 8–12KB RAM。对于一个 1,171 参数的模型，在仅 20KB RAM 的 MCU 上，这个开销不可接受。手写 C 只使用恰好需要的缓冲区（~9KB），为 HAL 驱动和栈留下充足空间。

## 开源协议

[GNU General Public License v3](LICENSE)
