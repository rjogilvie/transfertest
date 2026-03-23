import torch
import torch.nn as nn
import torch.optim as optim
import time
import sys
import signal
import json
from pathlib import Path

CHECKPOINT_DIR = Path("/workspace/transfertest/checkpoints")
CHECKPOINT_DIR.mkdir(exist_ok=True)
LOG_FILE = Path("/workspace/transfertest/train_log.jsonl")

class SimpleNet(nn.Module):
    def __init__(self, dim=2048):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, 10),
        )

    def forward(self, x):
        return self.layers(x)

def save_checkpoint(model, optimizer, epoch, loss):
    path = CHECKPOINT_DIR / f"ckpt_epoch_{epoch:04d}.pt"
    torch.save({
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "loss": loss,
    }, path)
    print(f"Checkpoint saved: {path}")

def train(epochs=100, batch_size=256, dim=2048, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    model = SimpleNet(dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # Synthetic dataset
    X = torch.randn(4096, dim, device=device)
    y = torch.randint(0, 10, (4096,), device=device)

    stop_flag = False
    def handle_signal(sig, frame):
        nonlocal stop_flag
        print("\nGraceful shutdown requested...")
        stop_flag = True
    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    for epoch in range(1, epochs + 1):
        if stop_flag:
            save_checkpoint(model, optimizer, epoch - 1, loss_val)
            print("Stopped gracefully.")
            break

        epoch_loss = 0.0
        for i in range(0, len(X), batch_size):
            xb = X[i:i+batch_size]
            yb = y[i:i+batch_size]

            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        loss_val = epoch_loss / (len(X) // batch_size)
        log = {"epoch": epoch, "loss": round(loss_val, 6), "time": time.strftime("%H:%M:%S")}

        with open(LOG_FILE, "a") as f:
            f.write(json.dumps(log) + "\n")

        if epoch % 5 == 0:
            print(f"Epoch {epoch:4d} | Loss: {loss_val:.6f}")
            save_checkpoint(model, optimizer, epoch, loss_val)

        time.sleep(0.3)  # Slow down to simulate longer training

if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    train(epochs=epochs)
