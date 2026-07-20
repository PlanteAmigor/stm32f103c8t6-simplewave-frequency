"""训练频率回归模型"""
import numpy as np, torch, torch.nn as nn, torch.optim as optim, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from data import get_dataloader, log_to_freq
from model import FreqRegressor

DEVICE = torch.device("xpu" if torch.xpu.is_available() else "cpu")
BATCH_SIZE, EPOCHS = 128, 100
print(f"Device: {DEVICE}")

train_loader, val_loader = get_dataloader(BATCH_SIZE, 40000, 8000)
model = FreqRegressor().to(DEVICE)
print(f"Params: {model.get_param_count():,}")

optimizer = optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
criterion = nn.MSELoss()
ckpt = os.path.join(os.path.dirname(__file__), "checkpoints")
os.makedirs(ckpt, exist_ok=True)

for epoch in range(1, EPOCHS + 1):
    model.train()
    for x, fn in train_loader:
        x, fn = x.to(DEVICE), fn.to(DEVICE)
        loss = criterion(model(x), fn)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    scheduler.step()

    model.eval()
    err, n = 0, 0
    with torch.no_grad():
        for x, fn in val_loader:
            x, fn = x.to(DEVICE), fn.to(DEVICE)
            err += np.abs(log_to_freq(model(x).cpu().numpy()) - log_to_freq(fn.cpu().numpy())).sum()
            n += len(x)
    mae = err / n
    if epoch % 5 == 0 or epoch == 1:
        print(f"E{epoch:3d}/{EPOCHS} | MAE_freq:{mae:5.0f}Hz")

torch.save(model.state_dict(), os.path.join(ckpt, "best.pt"))
print(f"Done! MAE_freq={mae:.0f}Hz")
