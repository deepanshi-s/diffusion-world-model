from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import CIFAR10
from torchvision.transforms import Compose
from torchvision import transforms



def get_dataloader(dataset_dir, batch_size):
    train_transforms = Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)), # normalize to range [-1, 1] for diffusion models
        transforms.RandomHorizontalFlip(0.5),
    ])
    val_transforms = Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ])

    train_dataset = CIFAR10(dataset_dir, True, train_transforms, download=True)
    val_dataset = CIFAR10(dataset_dir, False, val_transforms, download=True)

    train_dataloader = DataLoader(train_dataset, batch_size, shuffle=True, prefetch_factor=2, num_workers=4, pin_memory=True)
    val_dataloader = DataLoader(val_dataset, batch_size, shuffle=True, prefetch_factor=2, num_workers=4, pin_memory=True)

    return train_dataloader, val_dataloader