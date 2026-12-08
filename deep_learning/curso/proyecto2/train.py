from callbacks.early_stopping import EarlyStopping
from utils.device import get_device
from utils.plotting import plot_history
from datasets.mnist import get_mnist_loader
from engine.engine import evaluate, fit
from models.factory import create_model 

import torch
import torch.nn as nn
import torch.optim as optim


def train_model(
    batch_size: int,
    learning_rate: float,
    epochs: int = 100,
    patience: int = 10,
    min_delta: float = 1e-3,
):
    device = get_device()
    print(f"Training on {device}")

    train, val, test = get_mnist_loader(
        "data",
        batch_size
    )

    model = create_model("vgg11")
    model.to(device)

    # Función de pérdida
    criterion = nn.CrossEntropyLoss()

    # Optimizador
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    # Scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.1,
        patience=2
    )

    # Early stopping
    early_stopping = EarlyStopping(
        patience,
        min_delta
    )

    # Entrenamiento
    history = fit(
        model,
        train,
        val,
        criterion,
        optimizer,
        device,
        epochs,
        early_stopping,
        scheduler
    )

    return model, history, test, criterion, device


def main() -> None:
    batch_size = 64
    learning_rate = 0.2

    model, history, test, criterion, device = train_model(
        batch_size=batch_size,
        learning_rate=learning_rate
    )

    torch.save(
        model.state_dict(),
        "artifacts/best_model.pth"
    )

    test_loss = evaluate(
        model,
        test,
        criterion,
        device
    )

    print(f"Test loss {test_loss}")

    plot_history(history)


if __name__ == "__main__":
    main()
