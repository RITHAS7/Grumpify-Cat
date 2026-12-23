import os
import torch
import random
import numpy as np

def get_rng_state(train_loader):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
        "dataloader": train_loader.generator.get_state()
    }

def restore_rng_state(state, train_loader):
    random.setstate(state["python"])

    np.random.set_state(state["numpy"])

    torch.set_rng_state(state["torch"].cpu())

    if torch.cuda.is_available() and state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])

    train_loader.generator.set_state(
        state["dataloader"].cpu()
    )

def save_checkpoint(
    model,
    trainer,
    optimizer_G,
    optimizer_D_A,
    optimizer_D_B,
    scheduler_G,
    scheduler_D_A,
    scheduler_D_B,
    epoch,
    config,
    history,
    save_path,
    tmp_path=None,
    *,
    train_loader
):
    checkpoint = {
        "model": model.state_dict(),

        "optimizer_G": optimizer_G.state_dict(),
        "optimizer_D_A": optimizer_D_A.state_dict(),
        "optimizer_D_B": optimizer_D_B.state_dict(),

        "scheduler_G": scheduler_G.state_dict(),
        "scheduler_D_A": scheduler_D_A.state_dict(),
        "scheduler_D_B": scheduler_D_B.state_dict(),

        "epoch": epoch,


        "metrics": trainer.metrics if hasattr(trainer, "metrics") else None,
        "replay_buffer_A": [
            img.detach().cpu().clone()
            for img in trainer.pool_a.images
        ],

        "replay_buffer_B": [
            img.detach().cpu().clone()
            for img in trainer.pool_b.images
        ],
        "scaler": trainer.scaler.state_dict(),

        "rng_state": get_rng_state(train_loader),
        
        "config": config,
        "history": history
    }

    if tmp_path:
        torch.save(checkpoint, tmp_path)
        os.replace(tmp_path, save_path)
    else:
        torch.save(checkpoint, save_path)

def load_checkpoint(checkpoint_path, model, optimizer_G, optimizer_D_A, optimizer_D_B, scheduler_G, scheduler_D_A, scheduler_D_B, current_config):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    saved_config = checkpoint["config"]

    if saved_config != current_config:
        raise ValueError(
            "Current configuration does not match "
            "the checkpoint configuration."
        )

    model.load_state_dict(checkpoint["model"])

    optimizer_G.load_state_dict(checkpoint["optimizer_G"])
    optimizer_D_A.load_state_dict(checkpoint["optimizer_D_A"])
    optimizer_D_B.load_state_dict(checkpoint["optimizer_D_B"])

    scheduler_G.load_state_dict(checkpoint["scheduler_G"])
    scheduler_D_A.load_state_dict(checkpoint["scheduler_D_A"])
    scheduler_D_B.load_state_dict(checkpoint["scheduler_D_B"])

    epoch = checkpoint["epoch"]
    metrics = checkpoint["metrics"]
    replay_buffer_A = checkpoint["replay_buffer_A"]
    replay_buffer_B = checkpoint["replay_buffer_B"]
    rng_state = checkpoint["rng_state"]
    scaler_state = checkpoint["scaler"]
    config = checkpoint["config"]
    history = checkpoint["history"]

    return (epoch, saved_config, history, metrics, replay_buffer_A, replay_buffer_B,scaler_state, rng_state)