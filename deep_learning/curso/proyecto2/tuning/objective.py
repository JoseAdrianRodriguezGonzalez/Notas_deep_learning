import optuna

from train import train_model


def objective(trial: optuna.Trial) -> float:

    batch_size = trial.suggest_categorical(
        "batch_size",
        [32, 64, 128]
    )

    learning_rate = trial.suggest_float(
        "learning_rate",
        1e-4,
        1e-1,
        log=True
    )

    model, history, test, criterion, device = train_model(
        batch_size=batch_size,
        learning_rate=learning_rate
    )

    return min(history["val_loss"])
