
import yaml
import torch
from pathlib import Path

def save_checkpoint(model, target_path: str, model_name: str, is_best: bool, epoch: int):

    target_path = Path(target_path)
    # Create target directory if doestn exist
    target_path.mkdir(parents=True, exist_ok=True)

    # Create model save path
    if is_best:
        model_name += "_best"
    else:
        model_name += f"_{epoch}"

    model_save_path = target_path / f"{model_name}"

    # Save the model state_dict()
    print(f"[INFO] Saving model to: {model_save_path}")
    torch.save(obj=model.state_dict(),
               f=model_save_path)


def read_config(config_path: str) -> dict:
    """
    Read a yaml config file
    :param config_path:
    :return:
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return config