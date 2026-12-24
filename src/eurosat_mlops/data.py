"""
Descarga, division y transforms de set de datos eurosat
"""
from typing import Callable

import torch
import random
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torchvision.datasets import EuroSAT
import torchvision.transforms as transforms

def list_samples(root:str, relative:bool = False) -> list[tuple[str,str]]:
    """
    Create a list of samples with paths and their labels
    :param root: str
    :return: list[tuple[str,str]]
    """
    samples = []
    root = Path(root)
    data = sorted(list(root.rglob("*.jpg")))

    for sample in data:
        label = sample.parent.parts[-1]
        sample = sample.relative_to(root)
        samples.append((sample, label))

    return samples

def make_split(samples, seed: int = 42):
    """
    Make a split of samples
    :param samples:
    :param seed:
    :return:
    """
    samples_df = pd.DataFrame(samples, columns=["path", "label"])

    train_split = samples_df.groupby("label").sample(frac=0.7, random_state=seed)
    rest = samples_df.drop(train_split.index)
    val_split = rest.groupby("label").sample(frac=0.5, random_state=42)
    test_split = rest.drop(val_split.index)

    return train_split, val_split, test_split



class EuroSATDataset(Dataset):
    def __init__(self,root:str, data:pd.DataFrame, transform: Callable = None) -> None:
        self.root = Path(root)
        self.data = data
        self.labels = sorted(data["label"].unique())
        self.class_to_idx = {label: index for index, label in enumerate(self.labels)}
        self.transform = transform

        if(self.transform is None):
            self.transform = transforms.Compose([
                                transforms.PILToTensor()
                                ])

    def __numclasses__(self) -> int:
        return len(self.class_to_idx)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int):
        sample = self.data.iloc[index]

        image = Image.open(self.root / sample["path"])
        class_id = self.class_to_idx[sample["label"]]

        image = self.transform(image)
        return (image, class_id)



# Descargar el dataset
def downloand_eurosat(root:str, dl: bool = False) -> EuroSAT:
    """
    Download and extract eurosat dataset
    :param root: Root directory of dataset
    :param dl: Flag for downloading dataset
    :return: EuroSAT dataset
    """
    return EuroSAT(root=root, download=dl)

def get_dataloader(dataset: EuroSATDataset, batch_size:int = 4,
                   shuffle:bool = True, num_workers:int = 3, pin_mem:bool = True) -> DataLoader:
    """
    Get Dataloader for datasets
    :param dataset:
    :param transform:
    :return: torch.utils.data.DataLoader
    """
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_mem)
    return dataloader
