import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import VOCDetection
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

VOC_CLASSES = (
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
)

CLASS_TO_IDX = {
    name: idx
    for idx, name in enumerate(VOC_CLASSES)
}


class DetectionTransform:
    def __init__(self, size=(256, 256), augment=False):
        self.size = size
        self.augment = augment

    def __call__(self, image, boxes):
        original_width, original_height = image.size
        boxes = boxes.clone().reshape(-1, 4)
        # Volteo horizontal conjunto: imagen y cajas
        if self.augment and torch.rand(1).item() < 0.5:
            image = TF.hflip(image)
            if boxes.numel() > 0:
                xmin = boxes[:, 0].clone()
                xmax = boxes[:, 2].clone()
                boxes[:, 0] = original_width - xmax
                boxes[:, 2] = original_width - xmin
        # Resize: (height, width)
        new_height, new_width = self.size
        image = TF.resize(
            image,
            self.size,
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        # Escalar las coordenadas con sus respectivos ejes
        if boxes.numel() > 0:
            boxes[:, [0, 2]] *= new_width / original_width
            boxes[:, [1, 3]] *= new_height / original_height
        image = TF.to_tensor(image)
        return image, boxes


class VOCDetectionDataset(Dataset):
    def __init__(self, root, image_set, transform=None):
        self.dataset = VOCDetection(
            root=root,
            year="2012",
            image_set=image_set,
            download=True,
        )

        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, annotation = self.dataset[index]
        objects = annotation["annotation"].get("object", [])
        # VOC devuelve un diccionario si hay un objeto,
        # y una lista de diccionarios si hay varios.
        if isinstance(objects, dict):
            objects = [objects]
        boxes = []
        labels = []
        for obj in objects:
            class_name = obj["name"].strip()

            if class_name not in CLASS_TO_IDX:
                continue

            bbox = obj["bndbox"]

            # XML VOC: coordenadas de base 1.
            # Convertimos el extremo superior izquierdo
            # a coordenadas de base 0.
            xmin = float(bbox["xmin"]) - 1.0
            ymin = float(bbox["ymin"]) - 1.0
            xmax = float(bbox["xmax"])
            ymax = float(bbox["ymax"])

            width, height = image.size

            xmin = max(0.0, min(xmin, width))
            xmax = max(0.0, min(xmax, width))
            ymin = max(0.0, min(ymin, height))
            ymax = max(0.0, min(ymax, height))

            if xmax <= xmin or ymax <= ymin:
                continue

            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(CLASS_TO_IDX[class_name])

        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor(labels, dtype=torch.long)

        if self.transform is not None:
            image, boxes = self.transform(image, boxes)

        target = {
            "boxes": boxes,
            "labels": labels,
        }

        return image, target


def detection_collate_fn(batch):
    return tuple(zip(*batch))


def get_voc_detection_loaders(
    data_dir,
    batch_size=8,
    image_size=(256, 256),
    num_workers=0,
):
    train_transform = DetectionTransform(
        size=image_size,
        augment=True,
    )

    val_transform = DetectionTransform(
        size=image_size,
        augment=False,
    )

    train_dataset = VOCDetectionDataset(
        root=data_dir,
        image_set="train",
        transform=train_transform,
    )

    val_dataset = VOCDetectionDataset(
        root=data_dir,
        image_set="val",
        transform=val_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
    )

    return train_loader, val_loader
