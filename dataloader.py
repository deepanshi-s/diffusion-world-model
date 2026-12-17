from torch.utils.data import Dataset, Dataloader
from torchvision.datasets import CIFAR10





def get_dataloader(dataset_dir, batch_size):
    train_transforms = None
    val_transforms = None

    train_dataset = CIFAR10(dataset_dir, True, train_transforms)
    val_dataset = CIFAR10(dataset_dir, False, val_transforms)

    train_dataloader = Dataloader(train_dataset, batch_size, shuffle=True, prefetch_factor=2, num_workers=4, pin_memory=True)
    val_dataloader = Dataloader(val_dataset, batch_size, shuffle=True, prefetch_factor=2, num_workers=4, pin_memory=True)

    return train_dataloader, val_dataloader