import torch 
from torch.utils.data import DataLoader 
from torchvision import datasets 
from torchvision.transforms import functional as TF 
from torchvision.transforms import InterpolationMode 
class SegmentationTransform:

    def __init__(self,size=(256,256),augment=False):
        self.size =size 
        self.augment =augment
    def __call__(self, img):
        image = TF.resize(img,self.size,interpolation=InterpolationMode.BILINEAR,antialias=True)
        mask = TF.resize(img,self.size,interpolation=InterpolationMode.NEAREST)
        image=TF.to_tensor(img)
        mask =TF.pil_to_tensor(mask)
        mask = mask.squeeze(0)
        mask = mask.long() 
        return image,mask
def get_voc_loaders(data_dir,batch_size=8,image_size=(256,256)):
    transform=SegmentationTransform(image_size)

    train_dataset = datasets.VOCSegmentation(root=data_dir,year="2012",image_set="train",transform=transform,download=True)
    val_dataset = datasets.VOCSegmentation(root=data_dir,year="2012",image_set="val",transform=transform,download=True)
    train_loader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    val_loader=DataLoader(val_dataset,batch_size=batch_size,shuffle=False)
    return train_loader,val_loader
