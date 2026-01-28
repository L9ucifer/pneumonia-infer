import logging
import torch

def get_device():
    # CPU is fine for now; if you later use a GPU AMI this will flip automatically.
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def init_logger():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )
    return logging.getLogger("pneumonia-api")
