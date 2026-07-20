"""
数据: 频率回归 (10-100kHz)
输入: 120 点 ADC
输出: 对数归一化频率
"""
import numpy as np
from scipy import signal as scipy_signal
import torch
from torch.utils.data import Dataset, DataLoader

FS = 600000
DC_BIAS_V = 1.650
VREF = 3.300
BITS = 12
LSB = VREF / (2**BITS)
NOISE_STD = 0.007
SEQ_LEN = 180  # 保持 ~300µs 时间窗口

F_MIN = 10000
F_MAX = 100000
LOG_F_MIN = np.log(F_MIN)
LOG_F_RANGE = np.log(F_MAX) - np.log(F_MIN)

AMP_MIN_VPP = 0.020
AMP_MAX_VPP = 1.000

def freq_to_log(f): return (np.log(f) - LOG_F_MIN) / LOG_F_RANGE
def log_to_freq(n): return np.exp(n * LOG_F_RANGE + LOG_F_MIN)

class FreqDataset(Dataset):
    def __init__(self, num_samples=40000, seed=42):
        rng = np.random.RandomState(seed)
        log_fs = rng.uniform(LOG_F_MIN, LOG_F_MIN + LOG_F_RANGE, num_samples)
        self.freqs = np.exp(log_fs).astype(np.float32)
        log_as = rng.uniform(np.log(AMP_MIN_VPP), np.log(AMP_MAX_VPP), num_samples)
        self.amps = np.exp(log_as).astype(np.float32)
        self.types = rng.randint(0, 5, num_samples).astype(np.int32)
        self.phases = rng.uniform(0, 2*np.pi, num_samples).astype(np.float32)

    def __len__(self): return len(self.freqs)

    def __getitem__(self, idx):
        a, f, wt, p = self.amps[idx], self.freqs[idx], self.types[idx], self.phases[idx]
        t = np.arange(SEQ_LEN) / FS
        x = t * f + p / (2*np.pi)
        if wt == 0: s = np.sin(2*np.pi*x)
        elif wt == 1: s = scipy_signal.square(2*np.pi*x)
        elif wt == 2: s = scipy_signal.sawtooth(2*np.pi*x, 0.9)
        elif wt == 3: s = scipy_signal.sawtooth(2*np.pi*x, 0.1)
        else: s = scipy_signal.sawtooth(2*np.pi*x, 0.5)
        r = np.clip(DC_BIAS_V + (a/2)*s, 0, VREF) + np.random.normal(0, NOISE_STD, SEQ_LEN)
        r = np.round(r/LSB).astype(np.float32)
        r = np.clip(r, 0, 4095)
        # 峰值归一化: 零中心化 → 按信号实际峰值归一化, 不依赖固定 AMP_MAX
        r = r - DC_BIAS_V / LSB
        peak = np.max(np.abs(r))
        if peak < 1.0: peak = 1.0
        r = r / peak
        return torch.tensor(r), torch.tensor(freq_to_log(f))

def get_dataloader(batch_size=128, num_train=40000, num_val=8000):
    return (DataLoader(FreqDataset(num_train, 42), batch_size, shuffle=True, num_workers=0),
            DataLoader(FreqDataset(num_val, 99), batch_size, shuffle=False, num_workers=0))
