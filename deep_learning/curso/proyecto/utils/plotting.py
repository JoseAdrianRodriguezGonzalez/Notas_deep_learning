import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def plot_segmentation(
    images,
    masks,
    predictions,
):
    num_images = len(images)

    fig, axes = plt.subplots(
        3,
        num_images,
        figsize=(4 * num_images, 10),
    )

    if num_images == 1:
        axes = axes.reshape(3, 1)

    cmap = plt.get_cmap(
        "tab20",
        21,
    ).copy()

    cmap.set_bad("gray")

    for i in range(num_images):
        image = images[i].permute(
            1,
            2,
            0,
        )

        axes[0, i].imshow(image)
        axes[0, i].axis("off")

        mask = masks[i].cpu().numpy()
        mask = np.ma.masked_where(
            mask == 255,
            mask,
        )

        axes[1, i].imshow(
            mask,
            cmap=cmap,
            vmin=0,
            vmax=20,
        )

        axes[1, i].axis("off")

        axes[2, i].imshow(
            predictions[i].cpu(),
            cmap=cmap,
            vmin=0,
            vmax=20,
        )

        axes[2, i].axis("off")

    axes[0, 0].set_ylabel("Imagen")
    axes[1, 0].set_ylabel("Real")
    axes[2, 0].set_ylabel("Predicción")

    plt.tight_layout()
    plt.show()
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
    
