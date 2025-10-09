import torch
import numpy as np
import random
import matplotlib.pyplot as plt
import json
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score
from WandbUtils import log_plot_values


SEED = 42



def setSeed(seed=SEED):
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    np.random.seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True)


def worker_init_fn(worker_id, seed=42):
    worker_seed = seed + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)



def log_classification_report(true_labels, predicted_labels):
    precision = precision_score(true_labels, predicted_labels, average='macro', zero_division=0)
    recall = recall_score(true_labels, predicted_labels, average='macro', zero_division=0)
    f1 = f1_score(true_labels, predicted_labels, average='macro', zero_division=0)
    accuracy = accuracy_score(true_labels, predicted_labels)

    metrics_to_log = {
        "metrics/precision": precision,
        "metrics/recall": recall,
        "metrics/f1_score": f1,
        "metrics/accuracy": accuracy
    }

    log_plot_values(metrics_to_log)

    print(f"Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")





def log_model_grads(model, epoch):
    logging_data = {"epoch" : epoch + 1}
    for name, params in model.named_parameters():
        if params.grad is not None:
            logging_data[f"grad_mean/{name}"] = params.grad.abs().mean().item()

    log_plot_values(logging_data)

    



def plot_training_curve(path, training_losses, suffix=""):
    plt.figure(figsize=(10, 5))
    plt.plot(training_losses, label='Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training Curve')
    plt.legend()
    plt.grid(True)
    
    # Save before showing
    plt.savefig(f'{path}/images/training_curve_{suffix}.png', dpi=300, bbox_inches='tight')
    plt.show()


def saveCheckpoint(checkpoint, path="alzheimers_model.pth"):
    torch.save(checkpoint, path)
    print(f"Model saved to {path}")

def loadCheckpoint(path="alzheimers_model.pth", device='cpu'):
    checkpoint = torch.load(path, map_location=device)
    print(f"Model loaded from {path}")
    return checkpoint


def flexibleDevice():
    if torch.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")
    


def loadJson(path="config.json"):
    with open(path, 'r') as f:
        config = json.load(f)
    return config
    

config = loadJson("config.json")
device = flexibleDevice()