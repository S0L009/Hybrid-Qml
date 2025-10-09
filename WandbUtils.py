import wandb
from typing import Dict


# 21d54256fa5bd469830773ea2c41f820d76e2e12
# wandb.init(project="fsd", name="Run-1")




def log_plot_values(data: Dict):
    wandb.log(data)