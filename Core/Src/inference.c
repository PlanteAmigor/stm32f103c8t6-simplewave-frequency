/* SPDX-License-Identifier: GPL-3.0-or-later */
/* Copyright (C) 2026 PlanteAmigor */
/*
 * FreqRegressor inference engine for STM32F103C8T6
 * Architecture: Conv1D(1->6->12->18) + FC(18->9->1)
 * Params: 1,171, Input: 180 ADC samples @600kHz
 * Output: Frequency (Hz), 10k-100kHz
 */
#include "inference.h"
#include "model/weights.h"
#include <math.h>

// ADC physical constants (matches data.py)
#define DC_BIAS_ADC  2048.0f

// freq = exp(norm * LOG_F_RANGE + LOG_F_MIN)
#define LOG_F_MIN    9.210340f
#define LOG_F_RANGE  2.302585f

// Network dimensions (matches model.py)
#define IN_LEN   180
#define C1       6
#define C2       10
#define C3       14
#define L1       (IN_LEN / 2)   // 180/2 = 90
#define L2       (L1 / 2)       // 90/2  = 45

// =============================================================
// 基础算子实现 (所有操作均为 FP32, 无硬件 FPU 加速)
// =============================================================

/**
 * ReLU 激活函数
 * 相比标准 fmaxf(0,x), 手工内联避免函数调用开销
 */
static inline float relu_f(float x)
{
    return x > 0.0f ? x : 0.0f;
}

/**
 * BatchNorm 推理模式前向传播
 *
 * 训练好的 BatchNorm 在推理时使用累积的 running_mean/running_var:
 *   y = γ * (x - μ) / √(σ² + ε) + β
 *
 * 参数:
 *   x: 输入值
 *   g: γ (缩放因子, weights.h: backbone_N_weight)
 *   b: β (偏置,   weights.h: backbone_N_bias)
 *   m: μ (均值,   weights.h: backbone_N_running_mean)
 *   v: σ² (方差,  weights.h: backbone_N_running_var)
 *   ε: 1e-5 (防止除零, 与 PyTorch 默认值一致)
 */
static float bn_infer(float x, float g, float b, float m, float v)
{
    return g * (x - m) / sqrtf(v + 1e-5f) + b;
}

/**
 * 1D 卷积 + BatchNorm + ReLU 融合算子
 *
 * 等效于 PyTorch: Conv1d + BatchNorm1d + ReLU
 * 将三个操作合并为一个循环, 减少中间数据搬运。
 *
 * 内存布局: CHW (通道-高度-宽度), 连续存放:
 *   in[ch * ilen + i] 表示第 ch 通道第 i 个位置
 *
 * 参数:
 *   in:    输入张量 (ic × ilen)
 *   ic:    输入通道数
 *   ilen:  输入序列长度
 *   out:   输出张量 (oc × ilen, 卷积不改变长度因 same padding)
 *   oc:    输出通道数
 *   w:     卷积权重 (oc × ic × k)
 *   bias:  卷积偏置 (oc)
 *   gn..:  BatchNorm 参数 (γ, β, μ, σ²), 各为 oc 长度
 *   k:     卷积核大小 (Conv1/2: k=5, Conv3: k=3)
 *   p:     padding (Conv1/2: p=2, Conv3: p=1)
 *
 * 注意: 输出长度 = ilen (same padding, 不显式下采样)
 */
static void conv1d_bn_relu(const float* in, int ic, int ilen,
    float* out, int oc, const float* w, const float* bias,
    const float* gn, const float* gb, const float* gm, const float* gv,
    int k, int p)
{
    // 遍历每个输出通道
    for (int o = 0; o < oc; o++) {
        // 遍历每个输出位置
        for (int i = 0; i < ilen; i++) {
            float s = bias[o];  // 卷积偏置初始值

            // 累加所有输入通道 × 卷积核的贡献
            for (int c = 0; c < ic; c++)
                for (int j = 0; j < k; j++) {
                    // 计算输入索引 (带边界检查, 越界补 0)
                    int si = i + j - p;
                    float x = (si >= 0 && si < ilen)
                              ? in[c * ilen + si]
                              : 0.0f;
                    // w[o][c][j] × in[c][si]
                    s += w[o * ic * k + c * k + j] * x;
                }

            // BatchNorm + ReLU
            s = bn_infer(s, gn[o], gb[o], gm[o], gv[o]);
            out[o * ilen + i] = relu_f(s);
        }
    }
}

/**
 * MaxPool 1D, 核大小 2, 步长 2
 *
 * 相邻两取最大值, 序列长度减半:
 *   out[i] = max(in[2*i], in[2*i+1])
 *
 * 支持 in-place 操作 (out == in 时安全,
 * 因为每个输出位置只依赖两个输入位置且不重叠)
 */
static void maxpool2(const float* in, int c, int ilen, float* out)
{
    int olen = ilen / 2;  // 输出长度 = 输入长度 / 2
    for (int ch = 0; ch < c; ch++)
        for (int i = 0; i < olen; i++) {
            float a = in[ch * ilen + i * 2];
            float b = in[ch * ilen + i * 2 + 1];
            out[ch * olen + i] = (a > b) ? a : b;
        }
}

/**
 * AdaptiveAvgPool 1D → 输出长度 1
 *
 * 对每个通道的所有位置取平均值:
 *   out[ch] = (1/len) * Σ in[ch][i]
 *
 * 等效于 PyTorch nn.AdaptiveAvgPool1d(1)
 */
static void avgpool1(const float* in, int c, int len, float* out)
{
    float inv = 1.0f / len;
    for (int ch = 0; ch < c; ch++) {
        float s = 0.0f;
        for (int i = 0; i < len; i++)
            s += in[ch * len + i];
        out[ch] = s * inv;
    }
}

/**
 * 全连接层 + ReLU
 *
 *   out[o] = ReLU(b[o] + Σ w[o][i] * in[i])
 *
 * 用于分类器和回归器的隐藏层
 */
static void fc_relu(const float* in, int idim, float* out, int odim,
                    const float* w, const float* b)
{
    for (int o = 0; o < odim; o++) {
        float s = b[o];
        for (int i = 0; i < idim; i++)
            s += w[o * idim + i] * in[i];
        out[o] = relu_f(s);
    }
}

/**
 * 全连接层 (无激活, 线性输出)
 *
 *   out[o] = b[o] + Σ w[o][i] * in[i]
 *
 * 用于分类器输出 (logits, 无需激活) 和回归器输出 (线性幅度)
 */
static void fc_none(const float* in, int idim, float* out, int odim,
                    const float* w, const float* b)
{
    for (int o = 0; o < odim; o++) {
        float s = b[o];
        for (int i = 0; i < idim; i++)
            s += w[o * idim + i] * in[i];
        out[o] = s;
    }
}

// =============================================================
// 静态工作缓冲区
// =============================================================
// STM32F103 仅有 20KB RAM, 栈空间仅 ~1KB。所有大型缓冲区
// 声明为 static (位于 .bss 段) 而非栈上, 防止栈溢出。
//
// 各层输出所需最大浮点数:
//   Stage1 (Conv1):     C1*IN_LEN = 6*180   = 1080
//   Stage2 (Conv2 前):  C1*L1     = 6*90    = 540  (从 buf_a 读)
//   Stage2 (Conv2 后):  C2*L1     = 10*90   = 900  (写入 buf_b)
//   Stage3 (Conv3 后):  C3*L2     = 14*45   = 630  (写入 buf_a)
//
// 峰值使用: max(1080, 900, 630) = 1080 floats
// 需要两个缓冲区因为卷积不能 in-place 计算
// =============================================================
#define MAX_BUF  1080
static float buf_a[MAX_BUF];  // Conv1/MaxPool1 输出 + Conv3 输出
static float buf_b[MAX_BUF];  // Conv2/MaxPool2 输出
static float feat[C3];        // 特征向量: 14 floats
static float in[IN_LEN];      // 归一化输入: 180 floats

// =============================================================
// 推理入口 — 频率回归前向传播
// =============================================================
/**
 * 执行一次频率回归推理
 *
 * @param adc    DMA 传输完成的 ADC 原始值 (12-bit, 0~4095)
 * @param len    实际采样点数 (通常 = IN_LEN = 180)
 * @param out_freq_hz  输出: 估计频率 (Hz)
 */
void inference_run(uint16_t* adc, int len, float* out_freq_hz)
{
    // ---- 步骤 0: 输入预处理 (峰值归一化) ----
    // 零中心化 -> 按信号实际峰值归一化
    if (len > IN_LEN) len = IN_LEN;
    for (int i = 0; i < len; i++)
        in[i] = (float)adc[i] - DC_BIAS_ADC;
    for (int i = len; i < IN_LEN; i++) in[i] = 0.0f;
    float peak = 0.0f;
    for (int i = 0; i < IN_LEN; i++)
        if (fabsf(in[i]) > peak) peak = fabsf(in[i]);
    if (peak < 5.0f) peak = 5.0f;
    for (int i = 0; i < IN_LEN; i++)
        in[i] /= peak;

    // ---- 步骤 1: Conv1 + MaxPool ----
    //   输入: in[1×180]
    //   Conv1: 1ch→6ch, k=3, p=1 → buf_a[6×180]
    //   MaxPool/2: buf_a[6×180] → buf_a[6×90]
    conv1d_bn_relu(in, 1, IN_LEN, buf_a, C1,
        net_0_weight, net_0_bias,
        net_1_weight, net_1_bias,
        net_1_running_mean, net_1_running_var, 3, 1);
    maxpool2(buf_a, C1, IN_LEN, buf_a);

    // ---- 步骤 2: Conv2 + MaxPool ----
    //   输入: buf_a[6×90]
    //   Conv2: 6ch-10ch, k=3, p=1 -> buf_b[10x90]
    //   MaxPool/2: buf_b[10x90] -> buf_b[10x45]
    conv1d_bn_relu(buf_a, C1, L1, buf_b, C2,
        net_4_weight, net_4_bias,
        net_5_weight, net_5_bias,
        net_5_running_mean, net_5_running_var, 3, 1);
    maxpool2(buf_b, C2, L1, buf_b);

    // ---- 步骤 3: Conv3 + AdaptiveAvgPool ----
    //   输入: buf_b[10x45]
    //   Conv3: 10ch-14ch, k=3, p=1 -> buf_a[14x45]
    //   AvgPool: buf_a[14x45] -> feat[14]
    conv1d_bn_relu(buf_b, C2, L2, buf_a, C3,
        net_8_weight, net_8_bias,
        net_9_weight, net_9_bias,
        net_9_running_mean, net_9_running_var, 3, 1);
    avgpool1(buf_a, C3, L2, feat);

    // ---- 步骤 4: 频率回归头 ----
    //   FC(14-8)+ReLU -> FC(8-1) -> 对数归一化频率
    float fc1[8];
    fc_relu(feat, C3, fc1, 8, net_13_weight, net_13_bias);
    float log_norm[1];
    fc_none(fc1, 8, log_norm, 1, net_15_weight, net_15_bias);

    // ---- 步骤 5: 输出解析 ----
    //   对数归一化 → 频率 (Hz)
    //   freq = exp(log_norm * LOG_F_RANGE + LOG_F_MIN)
    *out_freq_hz = expf(log_norm[0] * LOG_F_RANGE + LOG_F_MIN);
}

void inference_init(void) { }
