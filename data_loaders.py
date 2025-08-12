import torch
from torchvision import datasets, transforms
from torch.utils.data import random_split, DataLoader, Subset

def get_data_loaders(train_dir='archive/train', test_dir='archive/test', batch_size=32):
    # Augmented transforms for the training data
    train_transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((48, 48)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.RandomCrop(48, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # Non-augmented transforms for the validation and test data
    val_test_transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # two datasets from  same folder but different transforms
    full_train_augmented = datasets.ImageFolder(root=train_dir, transform=train_transform)
    full_train_non_augmented = datasets.ImageFolder(root=train_dir, transform=val_test_transform)
    
    # Split the indices for train/validation split
    train_size = int(0.8 * len(full_train_augmented))
    val_size = len(full_train_augmented) - train_size
    train_indices, val_indices = random_split(range(len(full_train_augmented)), [train_size, val_size])

    # Subset objects with the correct transforms
    train_dataset = Subset(full_train_augmented, train_indices.indices)
    val_dataset = Subset(full_train_non_augmented, val_indices.indices)

    # Test dataset with non-augmented transforms
    test_dataset = datasets.ImageFolder(root=test_dir, transform=val_test_transform)

    # DataLoaders for training.py
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    return train_loader, val_loader, test_loader, full_train_augmented.classes