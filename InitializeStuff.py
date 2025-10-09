from torch.utils.data import DataLoader
from torchvision import transforms
from DatasetPrep import PrepareTorchDataset
from Model import AlzheimersModel
import torch
from Utils import (
    config, 
    device, 
    saveCheckpoint, 
    loadCheckpoint, 
    worker_init_fn, 
    setSeed
)
from TrainerUtils import (
    trainer, 
    validator
)
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from Utils import (
    plot_training_curve,
    log_model_grads
)
from WandbUtils import log_plot_values
import wandb


LOAD_CHECKPOINT = config["LOAD_CHECKPOINT"]
CHECKPOINT_EPOCH = config["CHECKPOINT_EPOCH"]
MODELS_PATH = config["MODELS_PATH"]
LEARNING_RATE = config["LEARNING_RATE"]
BATCH_SIZE = config["BATCH_SIZE"]
NUM_WORKERS = config["NUM_WORKERS"]
PREFETCH_FACTOR = config["PREFETCH_FACTOR"]
EPOCHS = config["EPOCHS"]
LR_SCHEDULER = config.get("LR_SCHEDULER", "step").lower()

setSeed()




def initialize_dataloader(batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS):
    imageShape = (224, 224)
    transform = transforms.Compose([
        transforms.Resize(imageShape),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], 
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    dataset_preparer = PrepareTorchDataset(transform=transform)
    train_set, val_set = dataset_preparer.prepare_dataset()
    
    train_dataloader = DataLoader(
        train_set, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        num_workers=num_workers,
        worker_init_fn=worker_init_fn,
        prefetch_factor=PREFETCH_FACTOR
    )

    val_dataloader = DataLoader(
        val_set, 
        batch_size=batch_size, 
        shuffle=False,  
        num_workers=num_workers,
        worker_init_fn=worker_init_fn,
        prefetch_factor=PREFETCH_FACTOR
    )

    class_weights = dataset_preparer.class_weights
    
    print("dataloader initialized")
    return train_dataloader, val_dataloader, class_weights








def main():
    train_dataloader, val_dataloader, class_weights = initialize_dataloader()

    model = AlzheimersModel(n_qubits=8, num_classes=4)

    # optimizer = torch.optim.Adam(
    #     model.parameters(), 
    #     lr=LEARNING_RATE
    # )
    optimizer = torch.optim.Adam([
        {"params": model.cnn_module.feature_extractor.parameters(), "lr": 1e-5},
        {"params": model.cnn_module.layers.parameters(), "lr": 1e-3},
        {"params": model.qml.parameters(), "lr": 1e-3},
        {"params": model.final_layers.parameters(), "lr": 1e-3},
    ])

    if LR_SCHEDULER == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    else:
        scheduler = StepLR(optimizer, step_size=10, gamma=0.5)

    start_epoch = 0
    num_epochs = EPOCHS

    if LOAD_CHECKPOINT:
        checkpoint_epoch = CHECKPOINT_EPOCH
        # MODELS_PATH
        checkpoint = loadCheckpoint(f"{MODELS_PATH}/checkpoint_epoch_{checkpoint_epoch}.pth")
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resuming training from epoch {start_epoch}")
        num_epochs += start_epoch  # Continue training for additional epochs


    criterion = torch.nn.CrossEntropyLoss(weight=class_weights.to(device))


    # training_losses = []
    for epoch in range(start_epoch, num_epochs):
        epoch_loss, current_lr, params_update = trainer(model, train_dataloader, criterion, optimizer, scheduler, device)

        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}")
        # training_losses.append(epoch_loss)

        val_loss = None
        if (epoch + 1) % 5 == 0:

            val_loss = validator(model, val_dataloader, criterion, device)
            print(f"Validation Loss - epoch [{epoch+1}/{num_epochs}]: {val_loss:.4f}")

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "loss": epoch_loss
            }
            saveCheckpoint(checkpoint, path=f"{MODELS_PATH}/checkpoint_epoch_{epoch+1}.pth")
            
        log_values = {
            "epoch": epoch + 1,
            "loss/train": epoch_loss,
            "learning_rate": current_lr
        }
        if val_loss is not None:
            log_values["loss/val"] = val_loss

        log_values.update(params_update)

        log_plot_values(log_values)

        log_model_grads(
            model=model,
            epoch=epoch
        )

    # plot_training_curve(MODELS_PATH, training_losses, suffix=f"{start_epoch}_to_{num_epochs}")
    return



if __name__ == "__main__":
    wandb.init(project="fsd", name="Run-1")
    main()





