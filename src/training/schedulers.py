import torch


def lr_multiplier(epoch, total_epochs, decay_start):
    if decay_start == total_epochs:
        return 1.0

    if epoch <= decay_start:
        return 1.0
    
    return max(0.0,(total_epochs - epoch)/ (total_epochs - decay_start))

def create_schedulers(optimizer_G,optimizer_D_A,optimizer_D_B, total_epochs, decay_start):
    scheduler_G = torch.optim.lr_scheduler.LambdaLR(
        optimizer_G,
        lr_lambda=lambda epoch: lr_multiplier(
            epoch,
            total_epochs,
            decay_start
        )
    )

    scheduler_D_A = torch.optim.lr_scheduler.LambdaLR(
        optimizer_D_A,
        lr_lambda=lambda epoch: lr_multiplier(
            epoch,
            total_epochs,
            decay_start
        )
    )

    scheduler_D_B = torch.optim.lr_scheduler.LambdaLR(
        optimizer_D_B,
        lr_lambda=lambda epoch: lr_multiplier(
            epoch,
            total_epochs,
            decay_start
        )
    )

    return scheduler_G, scheduler_D_A, scheduler_D_B