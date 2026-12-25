"""
Train loop module
"""

import torch
import torchvision

from .utils import save_checkpoint, build_transforms
from tqdm.auto import tqdm
from typing import Dict, Tuple
from datetime import datetime

import argparse
from eurosat_mlops.model import get_model
from eurosat_mlops.utils import read_config
from eurosat_mlops.data import EuroSATDataset, list_samples, make_split, get_dataloader

def train_step(model: torchvision.models,
               dataloader: torch.utils.data.DataLoader,
               loss_fn: torch.nn.Module,
               optimizer: torch.optim.Optimizer,
               device: torch.device)-> Tuple[float, float]:
    """
    Train a model for a single epoch, turns a target model to trainning mode an then runs through
    all the required training steps (forward pass, loss calculation, optimizer step)
    :param model: pytorch model
    :param dataloader: Dataloader object
    :param loss_fn: loss function
    :param optimizer: optimizer object
    :param device: device
    :return: A tuple of training loss and training accuracy
    """
    # Put model on train
    model.train()

    # Set up train loss and accuracy values
    train_loss, train_acc = 0.0, 0.0

    # Train loop

    for batch, (X, y) in enumerate(dataloader):

        X = X.to(device)
        y = y.to(device)

        # Forward pass
        y_pred = model(X)

        # 2 Calculate and accumulate loss
        loss = loss_fn(y_pred, y)
        train_loss += loss.item()

        # 3 Optimzer zero grad()
        optimizer.zero_grad()

        # 4 loss backguard
        loss.backward()

        # 5 Optimizer step
        optimizer.step()

        # Calculate and accumulate accuracy metric accos all batches
        # torch.argmax returns de index with the highest logist value
        # torch.softmax returns raw values into probs
        y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
        train_acc += (y_pred_class == y).sum().item()/len(y_pred)

    # Adjust metrics to get avarage loss and accuracy per batch
    train_loss = train_loss / len(dataloader)
    train_acc = train_acc / len(dataloader)

    return train_loss, train_acc

def val_step(model: torchvision.models,
             dataloader: torch.utils.data.DataLoader,
              loss_fn: torch.nn.Module,
             device: torch.device)-> Tuple[float, float]:

    """
    Test moodel for a single epoch, turns a target model to eval and then performs
    a forward pass on validation set
    :param model:
    :param dataloader:
    :param loss_fn:
    :param device:
    :return: A tuple of validation loss and validation accuracy
    """

    # put model in eval mode
    model.eval()

    # set up val loss and accuracy values
    val_loss, val_acc = 0.0, 0.0

    # turn on inference context manager
    with torch.inference_mode():
        for batch, (X, y) in enumerate(dataloader):

            # Send data to device
            X, y = X.to(device), y.to(device)

            # 1 Forward pass
            val_pred_logits = model(X)

            # 2 Calculate and accumulate loss
            loss = loss_fn(val_pred_logits, y)
            val_loss += loss.item()

            # Calculate and accumulate accuracy
            val_pred_labels = val_pred_logits.argmax(dim=1)
            val_acc += (val_pred_labels == y).sum().item()/len(val_pred_labels)

    val_loss = val_loss / len(dataloader)
    val_acc = val_acc / len(dataloader)
    return val_loss, val_acc

def train(model: torchvision.models,
          train_dataloader: torch.utils.data.DataLoader,
          val_dataloader: torch.utils.data.DataLoader,
          test_dataloader: torch.utils.data.DataLoader,
          optimizer: torch.optim.Optimizer,
          loss_fn: torch.nn.Module,
          epochs: int,
          device: torch.device,
          output_dir:str) -> Dict[str, float]:

    """
    Train and test a Pytorch model.

    Passes a target models through train_step() and val_step()
    functions for a number of epochs, training and testing the model un the same epoch loop

    Calculates, prints and stores evaluation metrics throughout

    :param model:
    :param train_dataloader:
    :param val_dataloader:
    :param optimizer:
    :param loss_fn:
    :param epochs:
    :param device:
    :return:
    """
    best_val_acc = 0.0
    # Creatre a empty results dictionary
    results = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }
    test_loss, test_acc = 0.0, 0.0

    run_name = output_dir + "/" + f"{model.__class__.__name__}_{datetime.now():%Y%m%d-%H%M%S}"

    for epoch in tqdm(range(epochs)):
        train_loss, train_acc = train_step(model,
                                           train_dataloader,
                                           loss_fn,
                                           optimizer,
                                           device)

        val_loss, val_acc = val_step(model,
                                     val_dataloader,
                                     loss_fn,
                                     device)
        save_checkpoint(model,run_name , model_name=model.__class__.__name__,is_best=False, epoch=epoch)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(model,run_name ,model_name=model.__class__.__name__,is_best=True, epoch=epoch)
            print(f"New best validation accuracy is {best_val_acc} | Epoch: {epoch}")

        print(
            f"Epoca: {epoch+1} | "
            f"Train Loss: {train_loss} | "
            f"Train Acc: {train_acc} | "
            f"Val Loss: {val_loss} | "
            f"Val Acc: {val_acc}"
        )
        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["val_loss"].append(val_loss)
        results["val_acc"].append(val_acc)

    best_model_path = run_name +"/"+model.__class__.__name__+"_best.pt"
    model.load_state_dict(torch.load(best_model_path))
    model.to(device)
    test_loss, test_acc = val_step(model,
                                   test_dataloader,
                                   loss_fn,
                                   device)
    print(f"Test Loss: {test_loss} | Test Acc: {test_acc}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-conf', '--ruta_config', type=str, help='Ruta al archiivo de configuracion')

    args = parser.parse_args()

    config = read_config(args.ruta_config)

    train_transforms = build_transforms(config["transforms"]["train"])
    test_transforms = build_transforms(config["transforms"]["test"])

    root = config["data"]["root"]
    BATCH_SIZE = config["train"]["batch"]
    NUM_WORKERS = config["train"]["num_workers"]
    OUTPUT_PATH = config["train"]["output_path"]
    LR = config["train"]["lr"]
    SEED = config["data"]["seed"]
    EPOCHS = config["train"]["epochs"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    samples = list_samples(root)

    train_df, val_df, test_df = make_split(samples, SEED)

    train_dataset = EuroSATDataset(root, train_df, transform=train_transforms)
    val_dataset = EuroSATDataset(root, val_df, transform=test_transforms)
    test_dataset = EuroSATDataset(root, test_df, transform=test_transforms)

    NUM_CLASSES = train_dataset.num_classes

    model = get_model(NUM_CLASSES)

    train_dataloader = get_dataloader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                                      pin_mem=True)
    val_dataloader = get_dataloader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
                                    pin_mem=True)
    test_dataloader= get_dataloader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=LR)

    model.to(device)

    results = train(model, train_dataloader, val_dataloader, test_dataloader, optimizer, loss_fn, epochs=EPOCHS, device=device,
                    output_dir=OUTPUT_PATH)

if __name__ == "__main__":

    main()