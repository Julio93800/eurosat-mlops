"""
Module to charge modelo for fine-tunning
"""

import torchvision.models as models
import torch

def get_model(num_classes:int) -> torch.nn.Module:
    """
    Charge model resnet18
    :return:
    """
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)

    return model

