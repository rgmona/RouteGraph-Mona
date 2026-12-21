from torchvision import transforms
from torchvision.transforms import InterpolationMode


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(
    image_size: int = 224,
    resize_size: int = 256,
    augmentation: str = "standard",
):
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    if augmentation == "none":
        train = transforms.Compose(
            [
                transforms.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                normalize,
            ]
        )
    elif augmentation == "light":
        train = transforms.Compose(
            [
                transforms.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
                transforms.RandomCrop(image_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]
        )
    elif augmentation == "standard":
        train = transforms.Compose(
            [
                transforms.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
                transforms.RandomResizedCrop(
                    image_size,
                    scale=(0.70, 1.00),
                    ratio=(0.90, 1.10),
                    interpolation=InterpolationMode.BICUBIC,
                ),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.RandomRotation(15, interpolation=InterpolationMode.BICUBIC),
                transforms.ColorJitter(
                    brightness=0.20,
                    contrast=0.20,
                    saturation=0.15,
                    hue=0.02,
                ),
                transforms.RandomAutocontrast(p=0.15),
                transforms.ToTensor(),
                normalize,
                transforms.RandomErasing(
                    p=0.25,
                    scale=(0.02, 0.12),
                    ratio=(0.3, 3.3),
                    value="random",
                ),
            ]
        )
    else:
        raise ValueError(f"Unknown augmentation preset: {augmentation}")

    test = transforms.Compose(
        [
            transforms.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train, test
