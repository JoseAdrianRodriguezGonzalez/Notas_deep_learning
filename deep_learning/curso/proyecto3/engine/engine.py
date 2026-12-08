import torch
from torch.utils import data

from callbacks import early_stopping
def train_one_epoch(model,dataloader,criterion,optimizer,device,):
    model.train()
    total_loss = 0.0
    total_images = 0
    for images, targets in dataloader:
        images = images.to(device)
        targets = [
            {
                key: value.to(device)
                for key, value in target.items()
            }
            for target in targets
        ]
        predictions = model(images)

        loss, loss_items = criterion(predictions,targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_images += batch_size
    return total_loss / max(total_images, 1)

def evaluate(
    model,dataloader,
    criterion,device):
    model.eval()
    total_loss = 0
    total_images = 0 
    with torch.no_grad():
        for images,targets in dataloader: 
            images=images.to(device)
            targets = [
                {
                    key: value.to(device)
                    for key, value in target.items()
                }
                for target in targets
            ]
            
            predictions=model(images)
            loss=criterion(predictions,targets)
            batch_size= images.size(0)
            total_loss += loss.item() * batch_size
            total_images +=batch_size
    return total_loss/max(total_images,1)
    
def fit(model,train_loader,val_loader,criterion,optimizer,device,num_epochs,early_stopping=None,scheduler=None):
    history = {"train_loss":[],
    "val_loss":[],"learning_rate":[]}
    for epoch in range(num_epochs):
        current_lr=optimizer.param_groups[0]["lr"]
        train_loss=train_one_epoch(model,train_loader,criterion,optimizer,device)
        val_loss=evaluate(model,val_loader,criterion,device)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["learning_rate"].append(current_lr)
        print(f"Epoch {epoch+1}/{num_epochs}|")
        print(f" train loss: {train_loss}")
        print(f" val loss: {val_loss}")
        print(f" Learning rate: {current_lr:.2e}")
        if scheduler is not None:
            scheduler.step(val_loss)
        if early_stopping is not None:
            early_stopping(model,val_loss)
            if early_stopping.early_stop:
                print("Eraly stopping triggered")
                break 
    return history

