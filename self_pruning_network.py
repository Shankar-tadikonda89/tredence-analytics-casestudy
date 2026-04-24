import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg") 
import numpy as np
import os
import json

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS      = 5
BATCH_SIZE  = 128
LR          = 1e-3
GATE_THRESH = 1e-2   
LAMBDAS     = [1e-5, 1e-4, 1e-3]

DATA_DIR    = "./data"
OUT_DIR     = "./outputs"
os.makedirs(OUT_DIR, exist_ok=True)

print(f"[device] Using: {DEVICE}")

class PrunableLinear(nn.Module):

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        self.gate_scores = nn.Parameter(torch.full((out_features, in_features), 2.0))

    def get_gates(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates        = self.get_gates()                  
        pruned_w     = self.weight * gates                 
        return F.linear(x, pruned_w, self.bias)

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}"

class SelfPruningNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            PrunableLinear(3072, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            PrunableLinear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            PrunableLinear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),

            PrunableLinear(256, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        return self.net(x)

    def prunable_layers(self):
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                yield m

def sparsity_loss(model: SelfPruningNet) -> torch.Tensor:
    total = sum(layer.get_gates().sum() for layer in model.prunable_layers())
    return total

def get_dataloaders():
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = torchvision.datasets.CIFAR10(DATA_DIR, train=True,  download=True, transform=train_tf)
    test_ds  = torchvision.datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=test_tf)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    return train_dl, test_dl

def train_one_epoch(model, loader, optimizer, lam):
    model.train()
    running_cls  = 0.0
    running_sp   = 0.0

    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        logits = model(imgs)

        cls_loss = F.cross_entropy(logits, labels)
        sp_loss  = sparsity_loss(model)
        loss     = cls_loss + lam * sp_loss

        loss.backward()
        optimizer.step()

        running_cls += cls_loss.item()
        running_sp  += sp_loss.item()

    n = len(loader)
    return running_cls / n, running_sp / n

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        preds = model(imgs).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return correct / total * 100.0 


@torch.no_grad()
def compute_sparsity(model, threshold=GATE_THRESH):
    all_gates = torch.cat([layer.get_gates().flatten() for layer in model.prunable_layers()])
    pruned    = (all_gates < threshold).sum().item()
    return pruned / all_gates.numel() * 100.0, all_gates.cpu().numpy()

def run_experiment(lam, train_dl, test_dl):
    print(f"\n{'='*60}")
    print(f"  λ = {lam}")
    print(f"{'='*60}")

    model     = SelfPruningNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history = {"cls_loss": [], "sp_loss": [], "val_acc": []}

    for epoch in range(1, EPOCHS + 1):
        cls_l, sp_l = train_one_epoch(model, train_dl, optimizer, lam)
        val_acc      = evaluate(model, test_dl)
        scheduler.step()

        history["cls_loss"].append(cls_l)
        history["sp_loss"].append(sp_l)
        history["val_acc"].append(val_acc)

        print(f"  Epoch {epoch:02d}/{EPOCHS}  "
              f"cls={cls_l:.4f}  sp={sp_l:.2f}  acc={val_acc:.2f}%")

    test_acc            = evaluate(model, test_dl)
    sparsity_pct, gates = compute_sparsity(model)

    print(f"\n  ► Final Test Accuracy : {test_acc:.2f}%")
    print(f"  ► Sparsity Level      : {sparsity_pct:.2f}%")

    return {
        "lambda"    : lam,
        "test_acc"  : test_acc,
        "sparsity"  : sparsity_pct,
        "gates"     : gates,
        "history"   : history,
        "model"     : model,
    }

def plot_gate_distributions(results):
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    if len(results) == 1:
        axes = [axes]

    for ax, r in zip(axes, results):
        gates = r["gates"]
        ax.hist(gates, bins=100, color="steelblue", edgecolor="none", alpha=0.85)
        ax.set_title(f"λ = {r['lambda']}\nacc={r['test_acc']:.1f}%  "
                     f"sparsity={r['sparsity']:.1f}%", fontsize=12)
        ax.set_xlabel("Gate value")
        ax.set_ylabel("Count")
        ax.set_xlim(-0.05, 1.05)
        ax.axvline(GATE_THRESH, color="red", linestyle="--", linewidth=1.2,
                   label=f"threshold ({GATE_THRESH})")
        ax.legend(fontsize=9)

    fig.suptitle("Distribution of Final Gate Values\n(Self-Pruning Network – CIFAR-10)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "gate_distributions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] Saved → {path}")
    return path


def plot_training_curves(results):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for r in results:
        lbl = f"λ={r['lambda']}"
        axes[0].plot(r["history"]["cls_loss"], label=lbl)
        axes[1].plot(r["history"]["val_acc"],  label=lbl)

    axes[0].set_title("Cross-Entropy Loss per Epoch")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].set_title("Validation Accuracy per Epoch")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.suptitle("Training Curves – Self-Pruning Network", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] Saved → {path}")
    return path

def generate_report(results):
    table_rows = "\n".join(
        f"| {r['lambda']:.0e} | {r['test_acc']:.2f}% | {r['sparsity']:.2f}% |"
        for r in results
    )

    md = f

    path = os.path.join(OUT_DIR, "report.md")
    with open(path, "w") as f:
        f.write(md)
    print(f"[report] Saved → {path}")
    return path


def main():
    train_dl, test_dl = get_dataloaders()

    results = []
    for lam in LAMBDAS:
        r = run_experiment(lam, train_dl, test_dl)
        results.append(r)

    plot_gate_distributions(results)
    plot_training_curves(results)

    generate_report(results)
    print("\n" + "="*60)
    print("  FINAL SUMMARY")
    print("="*60)
    print(f"  {'Lambda':<12} {'Test Acc':>10} {'Sparsity':>12}")
    print(f"  {'-'*36}")
    for r in results:
        print(f"  {r['lambda']:<12.0e} {r['test_acc']:>9.2f}%  {r['sparsity']:>10.2f}%")
    print("="*60)

    summary = [
        {"lambda": r["lambda"], "test_acc": r["test_acc"], "sparsity": r["sparsity"]}
        for r in results
    ]
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[done] All outputs written to ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
