import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot_history(history):
    epochs=range(1,len(history["train_loss"])+1)
    fig=plt.figure()
    plt.plot(epochs,history["train_loss"],label='Training loss')
    plt.plot(epochs,history["val_loss"],label="Val loss")
    plt.xlabel("epochs")
    plt.ylabel('loss')
    plt.legend()
    plt.grid(True)
    plt.savefig("epochs.png",dpi=300)
    
    plt.figure() 
    plt.plot(epochs,history["learning_rate"],label="Learning rate")
    plt.xlabel("epochs")
    plt.ylabel('learning rate')
    plt.yscale("log")
    plt.legend()
    plt.grid(True)
    plt.savefig("learning_rate.png",dpi=300)
def plot_forecast(
    targets,
    predictions,
    num_points=200,
):
    targets = targets[:num_points]
    predictions = predictions[:num_points]

    plt.figure(
        figsize=(12, 5)
    )

    plt.plot(
        targets,
        label="Real",
    )

    plt.plot(
        predictions,
        label="Predicción",
    )

    plt.xlabel("Tiempo")
    plt.ylabel("Temperatura (°C)")
    plt.legend()
    plt.tight_layout()
    
    plt.savefig("learning_rate.png",dpi=300)
