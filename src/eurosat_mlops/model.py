"""
Module to charge modelo for fine-tunning
"""

import torchvision.models as models
import torch

def get_model(num_classes:int) -> models.resnet18():
    """
    Charge model resnet18
    :return:
    """
    model = models.resnet18(pretrained=True)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)

    return model