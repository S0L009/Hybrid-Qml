import torch
from tqdm import tqdm
from Utils import (
    log_classification_report
)

def trainer(model, dataloader, criterion, optimizer, scheduler, device):
    model.train()
    running_loss = 0.0
    old_params = {
        name : params.clone().detach() 
        for name, params in model.named_parameters() if "cnn_module.feature_extractor" not in name
    }

    for inputs, labels in tqdm(dataloader, desc="Training: ", total=len(dataloader), leave=False):

        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)

    scheduler.step()
    current_learning_rate = optimizer.param_groups[0]['lr']
    epoch_loss = running_loss / len(dataloader.dataset)

    params_update = {
        f"param_update/{name}": (param - old_params[name]).abs().mean().item()
        for name, param in model.named_parameters() if "cnn_module.feature_extractor" not in name
    }
    del old_params
    return epoch_loss, current_learning_rate, params_update


def validator(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    predicted_labels = []
    true_labels = []
    softmax_func = torch.nn.Softmax(dim=1)

    for inputs, labels in tqdm(dataloader, desc="Validating: ", total=len(dataloader), leave=False):

        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        with torch.no_grad():
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            outputs = softmax_func(outputs)

            true_labels.extend(
                labels.cpu().numpy().tolist()
            )
            predicted_labels.extend(
                torch.max(outputs, 1)[1].cpu().numpy().tolist()
            )

        
        running_loss += loss.item() * inputs.size(0)
    
    log_classification_report(true_labels, predicted_labels)
    
    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss
