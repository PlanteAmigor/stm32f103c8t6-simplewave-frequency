"""测试频率回归模型"""
import numpy as np, torch, os, sys
from scipy import signal as scipy_signal
sys.path.insert(0, os.path.dirname(__file__))
from data import FS, DC_BIAS_V, LSB, VREF, NOISE_STD, SEQ_LEN, log_to_freq
from model import FreqRegressor

DEVICE = torch.device("xpu" if torch.xpu.is_available() else "cpu")
model = FreqRegressor().to(DEVICE)
model.load_state_dict(torch.load(os.path.dirname(__file__)+"/checkpoints/best.pt", map_location=DEVICE, weights_only=True))
model.eval()
print(f"Params: {model.get_param_count():,}")

wn = ["正弦","方波","正锯齿","反锯齿","三角"]
np.random.seed(42)

def gen(f, a, w):
    p = np.random.uniform(0, 2*np.pi)
    t = np.arange(SEQ_LEN)/FS * f + p/(2*np.pi)
    if w==0: s=np.sin(2*np.pi*t)
    elif w==1: s=scipy_signal.square(2*np.pi*t)
    elif w==2: s=scipy_signal.sawtooth(2*np.pi*t,0.9)
    elif w==3: s=scipy_signal.sawtooth(2*np.pi*t,0.1)
    else: s=scipy_signal.sawtooth(2*np.pi*t,0.5)
    r = np.clip(DC_BIAS_V+(a/2000)*s,0,VREF) + np.random.normal(0,NOISE_STD,SEQ_LEN)
    r = np.round(r/LSB).astype(np.float32)
    # 峰值归一化
    r = np.clip(r,0,4095) - DC_BIAS_V/LSB
    peak = np.max(np.abs(r))
    if peak < 1.0: peak = 1.0
    return torch.tensor(r/peak).unsqueeze(0).to(DEVICE)

print(f"\n{'Freq':>7} {'Amp':>5} {'Wave':>7} {'Pred':>7} {'Err':>7} {'Err%':>6}")
print("="*45)
t, err = 0, 0
for f in [10000,20000,30000,50000,80000,100000]:
    for a in [50, 100, 300, 600, 1000]:
        for w in range(5):
            inp = gen(f,a,w)
            with torch.no_grad():
                pf = log_to_freq(model(inp).item())
            e = pf - f
            err += abs(e); t += 1
            print(f"{f:>6}Hz {a:>4}mV {wn[w]:>7} {pf:>6.0f} {e:>+6.0f} {e/f*100:>+5.1f}%")

print(f"MAE: {err/t:.0f}Hz  (n={t})")
print(f"Params: {model.get_param_count():}")
