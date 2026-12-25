"""
Tiện ích dùng chung cho Giai đoạn 4 (Deep Learning) và Giai đoạn 5 (Test Evaluation & Grad-CAM).

Cung cấp Dataset, Transforms bảo toàn màu sắc theo Quyết định 2 (GĐ 2),
bộ khởi tạo 3 kiến trúc (`mobilenet_v3_large`, `resnet50`, `convnext_tiny`),
hàm đóng băng/mở khóa backbone và lớp mục tiêu cho Grad-CAM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import models, transforms

from .config import IMAGENET_MEAN, IMAGENET_STD, IMAGES_224_DIR, NUM_CLASSES

SUPPORTED_ARCHS: tuple[str, ...] = ("mobilenet_v3_large", "resnet50", "convnext_tiny", "efficientnet_b0")

ARCH_DISPLAY_NAMES: dict[str, str] = {
    "mobilenet_v3_large": "MobileNetV3-Large",
    "resnet50": "ResNet50",
    "convnext_tiny": "ConvNeXt-Tiny",
    "efficientnet_b0": "EfficientNet-B0",
}

DEFAULT_BATCH_SIZE_BY_ARCH: dict[str, int] = {
    "mobilenet_v3_large": 64,
    "resnet50": 64,
    "convnext_tiny": 32,
    "efficientnet_b0": 32,
}


def resolve_img_path(resized_rel_path: str, img_root: Path = IMAGES_224_DIR) -> Path:
    """Chuyển đường dẫn tương đối trong `metadata.csv` thành đường dẫn thực tế trên ổ đĩa."""
    rel_parts = Path(resized_rel_path).parts[-2:]
    return img_root / Path(*rel_parts)


class WheatDLDataset(Dataset):
    """Dataset PyTorch đặt ở top-level để tương thích DataLoader multiprocessing trên Windows."""

    def __init__(
        self,
        rel_paths: list[str],
        labels,
        transform,
        img_root: Path = IMAGES_224_DIR,
    ) -> None:
        self.paths = [resolve_img_path(p, img_root) for p in rel_paths]
        self.labels = [int(y) for y in labels]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.labels[idx]


def build_transforms(aug_policy: dict[str, Any] | None = None) -> tuple[transforms.Compose, transforms.Compose]:
    """Tạo `train_transform` (bảo toàn màu theo Quyết định 2) và `eval_transform`."""
    policy = aug_policy or {}
    rrc_cfg = policy.get("RandomResizedCrop", {"size": 224, "scale": [0.8, 1.0]})
    hflip_p = float(policy.get("RandomHorizontalFlip", {}).get("p", 0.5))
    vflip_p = float(policy.get("RandomVerticalFlip", {}).get("p", 0.3))
    rot_deg = float(policy.get("RandomRotation", {}).get("degrees", 15))
    cj_cfg = policy.get(
        "ColorJitter",
        {"brightness": 0.15, "contrast": 0.15, "saturation": 0.1, "hue": 0.02},
    )

    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                size=int(rrc_cfg.get("size", 224)),
                scale=tuple(float(x) for x in rrc_cfg.get("scale", (0.8, 1.0))),
            ),
            transforms.RandomHorizontalFlip(p=hflip_p),
            transforms.RandomVerticalFlip(p=vflip_p),
            transforms.RandomRotation(degrees=rot_deg),
            transforms.ColorJitter(
                brightness=float(cj_cfg.get("brightness", 0.15)),
                contrast=float(cj_cfg.get("contrast", 0.15)),
                saturation=float(cj_cfg.get("saturation", 0.1)),
                hue=float(cj_cfg.get("hue", 0.02)),
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def build_dl_model(
    arch: str,
    num_classes: int = NUM_CLASSES,
    dropout: float = 0.2,
    pretrained: bool = True,
) -> nn.Module:
    """Khởi tạo một trong 3 kiến trúc DL với đầu phân loại `num_classes` lớp."""
    if arch == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[3].in_features
        # Dùng inplace=False để bảo toàn tensor khi chạy Grad-CAM hook
        model.classifier[2] = nn.Dropout(p=dropout, inplace=False)
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model

    if arch == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout, inplace=False),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.convnext_tiny(weights=weights)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout, inplace=False),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=False),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(f"Kiến trúc không hỗ trợ: '{arch}'. Hợp lệ: {SUPPORTED_ARCHS}")


def _head_module(model: nn.Module, arch: str) -> nn.Module:
    if arch in ("mobilenet_v3_large", "convnext_tiny", "efficientnet_b0"):
        return model.classifier
    if arch == "resnet50":
        return model.fc
    raise ValueError(f"Kiến trúc không hỗ trợ: '{arch}'")


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool) -> None:
    """Đóng băng hoặc mở khóa backbone; luôn giữ đầu phân loại ở trạng thái huấn luyện."""
    for param in model.parameters():
        param.requires_grad = trainable
    head = _head_module(model, arch)
    for param in head.parameters():
        param.requires_grad = True


def split_head_and_backbone_params(
    model: nn.Module,
    arch: str,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Tách danh sách tham số đầu phân loại và backbone để áp dụng differential LR."""
    head = _head_module(model, arch)
    head_ids = {id(p) for p in head.parameters()}
    head_params = [p for p in head.parameters() if p.requires_grad]
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    return head_params, backbone_params


def get_gradcam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Trả về lớp feature map cuối cùng trước pooling để tính Grad-CAM."""
    if arch == "mobilenet_v3_large":
        return model.features[-1]
    if arch == "resnet50":
        return model.layer4[-1]
    if arch == "convnext_tiny":
        return model.features[-1][-1]
    if arch == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"Kiến trúc không hỗ trợ: '{arch}'")


def count_params_millions(model: nn.Module) -> float:
    """Đếm tổng số tham số của mô hình theo đơn vị triệu (M)."""
    return round(sum(p.numel() for p in model.parameters()) / 1e6, 3)


def load_dl_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    """Nạp checkpoint `.pth` đã lưu ở GĐ 4 và đưa về chế độ eval trên `device`."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = str(ckpt["arch"])
    num_classes = int(ckpt.get("num_classes", NUM_CLASSES))
    dropout = float(ckpt.get("dropout", 0.2))
    model = build_dl_model(arch=arch, num_classes=num_classes, dropout=dropout, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt
