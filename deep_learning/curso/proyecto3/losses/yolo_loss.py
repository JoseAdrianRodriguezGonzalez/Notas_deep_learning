import torch
import torch.nn as nn
import torch.nn.functional as F

class YOLOLoss(nn.Module):
    def __init__(
        self,
        num_classes: int = 20,
        image_size: tuple[int, int] = (256, 256),
        lambda_box: float = 5.0,
        lambda_obj: float = 1.0,
        lambda_noobj: float = 0.5,
        lambda_cls: float = 1.0,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.image_size = image_size

        self.lambda_box = lambda_box
        self.lambda_obj = lambda_obj
        self.lambda_noobj = lambda_noobj
        self.lambda_cls = lambda_cls

        self.bce = nn.BCEWithLogitsLoss(reduction="mean")
        self.ce = nn.CrossEntropyLoss()

    def forward(self, predictions, targets):
        """
        predictions: [B, S, S, 5 + num_classes]

        targets: lista de diccionarios:
            {
                "boxes":  Tensor[N, 4],  # xyxy en píxeles
                "labels": Tensor[N]      # clases entre 0 y C-1
            }

        Retorna:
            loss_total, loss_items
        """
        batch_size, grid_h, grid_w, _ = predictions.shape
        device = predictions.device

        if len(targets) != batch_size:
            raise ValueError(
                "El número de targets debe coincidir con el batch."
            )

        if grid_h != grid_w:
            raise ValueError("Esta implementación requiere una cuadrícula cuadrada.")

        S = grid_h
        image_h, image_w = self.image_size

        # Máscaras y objetivos de la cuadrícula
        obj_mask = torch.zeros(
            (batch_size, S, S), dtype=torch.bool, device=device
        )

        target_boxes = torch.zeros(
            (batch_size, S, S, 4), dtype=predictions.dtype, device=device
        )

        target_classes = torch.zeros(
            (batch_size, S, S), dtype=torch.long, device=device
        )

        # Asignar cada objeto a la celda donde cae su centro
        for b, target in enumerate(targets):
            boxes = target["boxes"].to(device=device, dtype=predictions.dtype)
            labels = target["labels"].to(device=device, dtype=torch.long)

            if boxes.numel() == 0:
                continue

            if boxes.ndim != 2 or boxes.shape[1] != 4:
                raise ValueError("Las cajas deben tener forma [N, 4].")

            if len(boxes) != len(labels):
                raise ValueError("Cada caja debe tener una etiqueta.")

            for box, label in zip(boxes, labels):
                xmin, ymin, xmax, ymax = box

                # Normalizar cajas respecto a las dimensiones de la imagen
                cx = ((xmin + xmax) / 2) / image_w
                cy = ((ymin + ymax) / 2) / image_h
                bw = (xmax - xmin) / image_w
                bh = (ymax - ymin) / image_h

                # Evitar coordenadas fuera de la imagen
                cx = cx.clamp(0, 1 - 1e-6)
                cy = cy.clamp(0, 1 - 1e-6)
                bw = bw.clamp(0, 1)
                bh = bh.clamp(0, 1)

                col = int((cx * S).item())
                row = int((cy * S).item())

                # Un único objeto por celda en esta versión
                if obj_mask[b, row, col]:
                    continue

                obj_mask[b, row, col] = True

                # x,y son offsets relativos a la celda
                target_boxes[b, row, col, 0] = cx * S - col
                target_boxes[b, row, col, 1] = cy * S - row

                # w,h son proporciones de la imagen
                target_boxes[b, row, col, 2] = bw
                target_boxes[b, row, col, 3] = bh

                target_classes[b, row, col] = label

        # Separar las salidas del modelo
        pred_xy_raw = predictions[..., 0:2]
        pred_wh_raw = predictions[..., 2:4]
        pred_obj_raw = predictions[..., 4]
        pred_cls = predictions[..., 5:]

        # x,y y w,h se interpretan como valores normalizados
        pred_xy = torch.sigmoid(pred_xy_raw)
        pred_wh = torch.sigmoid(pred_wh_raw)

        # Máscara de celdas con objetos y sin objetos
        noobj_mask = ~obj_mask

        # 1. Pérdida de localización
        if obj_mask.any():
            pred_boxes = torch.cat(
                (pred_xy[obj_mask], pred_wh[obj_mask]), dim=-1
            )
            true_boxes = target_boxes[obj_mask]

            pred_wh_sqrt = torch.sqrt(pred_boxes[:, 2:4].clamp(min=1e-6))
            true_wh_sqrt = torch.sqrt(true_boxes[:, 2:4].clamp(min=1e-6))

            loss_xy = F.mse_loss(
                pred_boxes[:, 0:2],
                true_boxes[:, 0:2],
            )

            loss_wh = F.mse_loss(pred_wh_sqrt, true_wh_sqrt)

            loss_box = loss_xy + loss_wh

            # 2. Confianza: positivo para las celdas con objetos
            loss_obj = self.bce(
                pred_obj_raw[obj_mask],
                torch.ones_like(pred_obj_raw[obj_mask]),
            )

            # 3. Clasificación
            loss_cls = self.ce(
                pred_cls[obj_mask],
                target_classes[obj_mask],
            )
        else:
            # Permite entrenar batches sin objetos
            loss_box = predictions.sum() * 0.0
            loss_obj = predictions.sum() * 0.0
            loss_cls = predictions.sum() * 0.0

        # Penalizar confianza en celdas vacías
        if noobj_mask.any():
            loss_noobj = self.bce(
                pred_obj_raw[noobj_mask],
                torch.zeros_like(pred_obj_raw[noobj_mask]),
            )
        else:
            loss_noobj = predictions.sum() * 0.0

        # Pérdida total
        loss_total = (
            self.lambda_box * loss_box
            + self.lambda_obj * loss_obj
            + self.lambda_noobj * loss_noobj
            + self.lambda_cls * loss_cls
        )

        loss_items = {
            "box": loss_box.detach(),
            "obj": loss_obj.detach(),
            "noobj": loss_noobj.detach(),
            "cls": loss_cls.detach(),
        }

        return loss_total, loss_items

