from callbacks.early_stopping import EarlyStopping
from utils.device import get_device
from utils.plotting import plot_history,plot_segmentation
from datasets.voc import get_voc_loaders 
#from datasets.mnist import get_mnist_loader
#from engine.engine import evaluate, fit
from engine.engine import fit 
#from models.factory import create_model 
from models.unet import UNet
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

    train, val = get_voc_loaders("data",batch_size=batch_size)

#    model = create_model("vgg11")
    
    model = UNet() 
    model.to(device)

    # Función de pérdida
    criterion = nn.CrossEntropyLoss()

    # Optimizador
    optimizer = optim.AdamW(model.parameters(),lr=learning_rate)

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
    model.eval() 
    images,masks=next(iter(val))
    with torch.inference_mode():
        outputs=model(images.to(device))
    predictions=outputs.argmax(dim=1)
    plot_history(history)

    plot_segmentation(images,masks,outputs)



def main() -> None:
    batch_size = 8
    learning_rate = 1e-3

    train_model(
        batch_size=batch_size,
        learning_rate=learning_rate
    )

   # test_loss = evaluate(
   #     model,
   #     test,
   #     criterion,
   #     device
   # )

   # print(f"Test loss {test_loss}")
    #model.eval() 
    #images,masks=next(iter(val_loader))
   
if __name__ == "__main__":
    main()
