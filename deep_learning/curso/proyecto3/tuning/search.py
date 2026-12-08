import optuna

from tuning.objective import objective


def main():

    study = optuna.create_study(
        direction="minimize"
    )

    study.optimize(
        objective,
        n_trials=20
    )

    print("Best parameters:")
    print(study.best_params)

    print("Best value:")
    print(study.best_value)


if __name__ == "__main__":
    main()
