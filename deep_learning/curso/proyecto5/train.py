from callbacks.early_stopping import EarlyStopping
from utils.device import get_device
from utils.plotting import plot_history
from datasets.series import get_jena_loaders
from engine.engine import evaluate, fit
from models.lstm import LSTMForecaster
from utils.plotting import plot_forecast
import torch
import torch.nn as nn
import torch.optim as optim


def train_model(
    batch_size: int,
    learning_rate: float,
    epochs: int = 10,
    patience: int = 10,
    min_delta: float = 1e-3,
):
    device = get_device()
    print(f"Training on {device}")

    train, val, test,mean,std = get_jena_loaders(
        "data",
        batch_size
    )

    model = LSTMForecaster()
    model.to(device)

    # Función de pérdida
    criterion = nn.MSELoss()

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

    return model, history, test, criterion, device,mean,std 


def main() -> None:
    batch_size = 64
    learning_rate = 0.2

    model, history, test, criterion, device,mean,std = train_model(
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
    model.eval()
    all_targets=[]
    all_predictions=[]
    with torch.inference_mode():
        for inputs,targets in test:
            inputs = inputs.to(device)
            outputs=model(inputs)
            all_targets.append(targets.squeeze(-1))
            all_predictions.append(outputs.squeeze(-1))
    targets=torch.cat(all_targets)
    predictions=torch.cat(all_predictions)
    targets=targets*std+mean 
    predictions=predictions*std+mean 
    plot_forecast(targets.cpu().numpy(),predictions.cpu().numpy())
if __name__ == "__main__":
    main()
