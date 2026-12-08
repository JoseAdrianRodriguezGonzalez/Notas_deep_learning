import os
import torch
import torch.optim as optim
from callbacks.early_stopping import EarlyStopping
from utils.device import get_device
from utils.plotting import plot_history
from datasets.voc_detection import get_voc_detection_loaders
from engine.engine import evaluate, fit
from models.factory import create_model
from losses.yolo_loss import YOLOLoss

NUM_CLASSES = 20

def train_model(
    batch_size: int,
    learning_rate: float,
    epochs: int = 100,
    patience: int = 10,
    min_delta: float = 1e-3,
):
    device = get_device()
    print(f"Training on {device}")
    # Dataset de detección VOC 2012
    train, val = get_voc_detection_loaders(data_dir="data",batch_size=batch_size,image_size=(256, 256))
    # Modelo YOO implementado por nosotros
    model = create_model(
        "yolo",
        num_classes=NUM_CLASSES,
    ).to(device)
    # Pérdida específica para detección YOLO
    criterion = YOLOLoss(
        num_classes=NUM_CLASSES,
    )

    # Optimizador
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=1e-4,
    )

    # Scheduler basado en la pérdida de validación
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.1,
        patience=2,
    )

    # Early stopping
    early_stopping = EarlyStopping(
        patience=patience,
        min_delta=min_delta,
    )

    # Entrenamiento
    history = fit(
        model=model,
        train_loader=train,
        val_loader=val,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        num_epochs=epochs,
        early_stopping=early_stopping,
        scheduler=scheduler,
    )

    return model, history, val, criterion, device


def main() -> None:
    batch_size = 8
    learning_rate = 1e-3

    model, history, val, criterion, device = train_model(
        batch_size=batch_size,
        learning_rate=learning_rate,
    )

    os.makedirs("artifacts", exist_ok=True)

    torch.save(
        model.state_dict(),
        "artifacts/yolo_model.pth",
    )

    val_loss = evaluate(
        model,
        val,
        criterion,
        device,
    )

    print(f"Validation loss: {val_loss:.4f}")

    plot_history(history)


if __name__ == "__main__":
    main()

