import argparse
from itertools import islice
from pathlib import Path
import random
import numpy as np
import torch

from src.models.cyclegan import CycleGAN
from src.data.loaders import create_dataloaders
from src.training.trainer import CycleGANTrainer, create_optimizers
from src.training.schedulers import create_schedulers
from src.utils.checkpoints import load_checkpoint, save_checkpoint
from src.utils.visualization import save_validation_samples
from src.utils.checkpoints import restore_rng_state
from src.utils.logging import log_to_csv

def load_config(config_path):
    import yaml

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return config

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def main():

    # Parse arguments.
    parser = argparse.ArgumentParser(description="Train a CycleGAN model.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the configuration file."
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a checkpoint to resume training from."
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a quick smoke test with a small number of epochs."
    )

    args = parser.parse_args()

    # Load configuration.
    config_path = args.config
    config = load_config(config_path)

    resume_path = args.resume
    smoke_test = args.smoke_test

    # Set random seeds.
    seed = config["experiment"]["seed"]
    set_seed(seed)
    # Select device.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    experiment_name = config["experiment"]["name"]

    output_dir = (
        Path(config["logging"]["output_dir"])
        / experiment_name
    )

    checkpoint_dir = (
        Path(config["logging"]["checkpoint_dir"])
        / experiment_name
    )

    metrics_path = output_dir / "metrics.csv"

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Create DataLoaders.
    train_loader, val_loader, test_loader = create_dataloaders(
        dataset_root=config["data"]["dataset_root"],
        manifest_path=config["data"]["manifest_path"],
        image_size=config["data"]["image_size"],
        batch_size=config["data"]["batch_size"],
        num_workers=config["data"]["num_workers"],
        seed=seed
    )

    fixed_batch = next(iter(val_loader))

    # Create CycleGAN.
    model = CycleGAN(
        in_channels=config["model"]["input_channels"],
        out_channels=config["model"]["output_channels"],
        base_channels=config["model"]["base_channels"],
        num_residual_blocks=config["model"]["num_residual_blocks"]
    ).to(device)

    # Create optimizers.
    optimizer_G, optimizer_D_A, optimizer_D_B = create_optimizers(
        model,
        lr_G=config["training"]["learning_rate_G"],
        lr_D=config["training"]["learning_rate_D"],
        betas=(config["training"]["beta1"], config["training"]["beta2"])
    )

    # Create schedulers.
    scheduler_G, scheduler_D_A, scheduler_D_B = create_schedulers(
        optimizer_G,
        optimizer_D_A,
        optimizer_D_B,
        total_epochs=config["training"]["epochs"],
        decay_start=config["training"]["decay_start"]
    )
    # Create trainer.
    trainer = CycleGANTrainer(
        model=model,
        optimizer_G=optimizer_G,
        optimizer_D_A=optimizer_D_A,
        optimizer_D_B=optimizer_D_B,
        lambda_cycle=config["training"]["lambda_cycle"],
        lambda_identity=config["training"]["lambda_identity"],
        pool_size=config["training"]["pool_size"],
        device=device,
        mixed_precision=config["training"]["mixed_precision"]
    )

    # Resume checkpoint if requested.
    if resume_path:
        epoch, saved_config, history, metrics, replay_buffer_A, replay_buffer_B, scaler_state, rng_state = load_checkpoint(
            resume_path,
            model,
            optimizer_G,
            optimizer_D_A,
            optimizer_D_B,
            scheduler_G,
            scheduler_D_A,
            scheduler_D_B,
            current_config=config
        )
        print(f"Resumed from epoch {epoch}")

        trainer.pool_a.images = [
            image.to(device)
            for image in replay_buffer_A
        ]

        trainer.pool_b.images = [
            image.to(device)
            for image in replay_buffer_B
        ]

        trainer.scaler.load_state_dict(scaler_state)

        if history:
            log_to_csv(history, metrics_path)
        global_step = (
            history[-1]["global_step"]
            if history
            else 0
        )

        restore_rng_state(rng_state, train_loader)
    else:
        epoch = 0
        metrics = None
        history = []
        global_step = 0
        replay_buffer_A = None
        replay_buffer_B = None
        rng_state = None

        save_validation_samples(
            model,
            fixed_batch,
            device,
            save_path=output_dir / "validation_samples" / f"epoch_{epoch}.png"
        )

    if smoke_test:
        model.train()

        for batch in islice(train_loader, 5):
            metrics = trainer.train_step(batch)
            print(metrics)

        save_validation_samples(
            model,
            fixed_batch,
            device,
            save_path=output_dir / "smoke_test_samples" / "smoke_test.png"
        )

        print("Smoke test completed successfully.")

        return
    else:
        start_epoch = epoch + 1
        total_epochs = config["training"]["epochs"]

    for epoch in range(start_epoch, total_epochs + 1):

        metrics = trainer.train_one_epoch(train_loader)
        global_step += len(train_loader)

        record = {
            "epoch": epoch,
            "global_step": global_step,
            **metrics,
            "lr_G": optimizer_G.param_groups[0]["lr"],
            "lr_D_A": optimizer_D_A.param_groups[0]["lr"],
            "lr_D_B": optimizer_D_B.param_groups[0]["lr"]
        }

        history.append(record)
        
        # Log metrics and learning rates.
        print(record)

        scheduler_G.step()
        scheduler_D_A.step()
        scheduler_D_B.step()

        # Save validation samples.
        if epoch % config["logging"]["sample_every"] == 0:
            save_validation_samples(
                model,
                fixed_batch,
                device,
                save_path=output_dir / "validation_samples" / f"epoch_{epoch}.png"
            )

        # Save checkpoint.
        save_checkpoint(
            model,
            trainer,
            optimizer_G,
            optimizer_D_A,
            optimizer_D_B,
            scheduler_G,
            scheduler_D_A,
            scheduler_D_B,
            epoch=epoch,
            config=config,
            history=history,
            save_path=checkpoint_dir / f"latest.pth",
            tmp_path=checkpoint_dir / f"tmp_latest.pth",
            train_loader=train_loader
        )

        if epoch % config["logging"]["checkpoint_every"] == 0:
            save_checkpoint(
                model,
                trainer,
                optimizer_G,
                optimizer_D_A,
                optimizer_D_B,
                scheduler_G,
                scheduler_D_A,
                scheduler_D_B,
                epoch=epoch,
                config=config,
                history=history,
                save_path=checkpoint_dir / f"checkpoint_epoch_{epoch}.pth",
                tmp_path=checkpoint_dir / f"tmp_checkpoint_epoch_{epoch}.pth",
                train_loader=train_loader
            )

        log_to_csv(history, metrics_path)


if __name__ == "__main__":
    main()