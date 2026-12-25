
import yaml
import torch
import importlib
from pathlib import Path
from torchvision.transforms import v2

def build_transforms(transform_list):
    transforms = []
    for item in transform_list:
        # Importa el módulo dinámicamente (v1 o v2)
        module = importlib.import_module(item["module"])
        # Obtiene la clase de la transformación
        transform_cls = getattr(module, item["name"])
        # Instancia la clase pasando los parámetros del YAML
        params = item.get("params", {})
        transforms.append(transform_cls(**params))

    return v2.Compose(transforms)

def save_checkpoint(model, target_path: str, model_name: str, is_best: bool, epoch: int):

    target_path = Path(target_path)
    # Create target directory if doestn exist
    target_path.mkdir(parents=True, exist_ok=True)

    # Create model save path
    if is_best:
        model_name += "_best.pt"
    else:
        model_name += f"_{epoch}.pt"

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