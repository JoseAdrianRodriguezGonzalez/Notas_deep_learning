import torch 
from torch.utils.data import Dataset,DataLoader 
from torchvision import datasets 
from torchvision.transforms import functional as TF 
from torchvision.transforms import InterpolationMode 
class SegmentationTransform:

    def __init__(self,size=(256,256),augment=False):
        self.size =size 
        self.augment =augment 
    def __call__(self, image,mask):
        if self.augment:
            if torch.rand(1).item()<0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
        image = TF.resize(image,self.size,interpolation=InterpolationMode.BILINEAR,antialias=True)
        mask = TF.resize(mask,self.size,interpolation=InterpolationMode.NEAREST)
        image=TF.to_tensor(image)
        mask =TF.pil_to_tensor(mask)
        mask = mask.squeeze(0)
        mask = mask.long() 
        return image,mask
class VOCDataset(Dataset):
    def __init__(self,root,image_set,transform):
        self.dataset=datasets.VOCSegmentation(root=root,year="2012",image_set=image_set,download=True)
        self.transform= transform
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, index):
        image,mask=self.dataset[index]
        image,mask=self.transform(image,mask)
        return image,mask 
def get_voc_loaders(data_dir,batch_size=8,image_size=(256,256)):
    train_transform=SegmentationTransform(size=image_size,augment=True)
    val_transform=SegmentationTransform(size=image_size,augment=False)
    train_dataset=VOCDataset(root=data_dir,image_set="train",transform=train_transform)
    val_dataset=VOCDataset(root=data_dir,image_set="val",transform=val_transform)
    train_loader=DataLoader(train_dataset,batch_size=batch_size,shuffle=True)
    val_loader=DataLoader(val_dataset,batch_size=batch_size,shuffle=True)
    return train_loader,val_loader

