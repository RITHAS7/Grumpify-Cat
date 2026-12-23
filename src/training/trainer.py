from itertools import chain

import torch

from src.training.losses import compute_generator_losses, discriminator_lsgan_loss
from src.training.image_pool import ImagePool
from tqdm import tqdm


class CycleGANTrainer:

    def __init__(
        self,
        model,
        optimizer_G,
        optimizer_D_A,
        optimizer_D_B,
        device,
        lambda_cycle=10.0,
        lambda_identity=5.0,
        pool_size=50,
        mixed_precision=False
    ):
        # Store arguments.
        self.model = model
        self.optimizer_G = optimizer_G
        self.optimizer_D_A = optimizer_D_A
        self.optimizer_D_B = optimizer_D_B
        self.device = device
        self.lambda_cycle = lambda_cycle
        self.lambda_identity = lambda_identity
        self.mixed_precision = (
            mixed_precision
            and torch.device(device).type == "cuda"
        )

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.mixed_precision
        )

        # Create two replay buffers.
        self.pool_a = ImagePool(pool_size)
        self.pool_b = ImagePool(pool_size)

    def train_step(self, batch):
        real_a = batch["A"].to(self.device)
        real_b = batch["B"].to(self.device)

        self.model.D_A.requires_grad_(False)
        self.model.D_B.requires_grad_(False)

        self.optimizer_G.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=torch.device(self.device).type,
            dtype=torch.float16,
            enabled=self.mixed_precision
        ):
            results = compute_generator_losses(
                self.model.G_AB,
                self.model.G_BA,
                self.model.D_A,
                self.model.D_B,
                real_a,
                real_b,
                self.lambda_cycle,
                self.lambda_identity
            )

        self.scaler.scale(results["loss_G"]).backward()

        self.scaler.step(self.optimizer_G)

        fake_a = self.pool_a.query(
            results["fake_a"].detach()
        )

        fake_b = self.pool_b.query(
            results["fake_b"].detach()
        )

        self.model.D_A.requires_grad_(True)
        self.model.D_B.requires_grad_(True)

        self.optimizer_D_A.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=torch.device(self.device).type,
            dtype=torch.float16,
            enabled=self.mixed_precision
        ):
            d_a_real = self.model.D_A(real_a)
            d_a_fake = self.model.D_A(fake_a)

            loss_D_A = discriminator_lsgan_loss(
                d_a_real,
                d_a_fake
            )

        self.scaler.scale(loss_D_A).backward()

        self.scaler.step(self.optimizer_D_A)

        self.optimizer_D_B.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=torch.device(self.device).type,
            dtype=torch.float16,
            enabled=self.mixed_precision
        ):
            d_b_real = self.model.D_B(real_b)
            d_b_fake = self.model.D_B(fake_b)

            loss_D_B = discriminator_lsgan_loss(
                d_b_real,
                d_b_fake
            )

        self.scaler.scale(loss_D_B).backward()

        self.scaler.step(self.optimizer_D_B)

        self.scaler.update()

        self.metrics = {
            key: value.detach().item()
            for key, value in results.items()
            if key.startswith("loss_")
        }
        self.metrics["loss_D_A"] = loss_D_A.item()
        self.metrics["loss_D_B"] = loss_D_B.item()

        return self.metrics

    def train_one_epoch(self, train_loader):
        self.model.train()

        total_metrics = {}
        
        progress = tqdm(train_loader)
        for batch in progress:
            self.train_step(batch)

            for key, value in self.metrics.items():
                total_metrics[key] = (
                    total_metrics.get(key, 0.0) + value
                )

            progress.set_postfix(
                G=f"{self.metrics['loss_G']:.3f}",
                D_A=f"{self.metrics['loss_D_A']:.3f}",
                D_B=f"{self.metrics['loss_D_B']:.3f}"
            )
        
        return {key: value / len(train_loader) for key, value in total_metrics.items()}

def create_optimizers(model, lr_G=0.0002, lr_D=0.0002, betas=(0.5, 0.999)):
    optimizer_G = torch.optim.Adam(
        chain(
            model.G_AB.parameters(),
            model.G_BA.parameters()
        ),
        lr=lr_G,
        betas=betas
    )

    optimizer_D_A = torch.optim.Adam(
        model.D_A.parameters(),
        lr=lr_D,
        betas=betas
    )

    optimizer_D_B = torch.optim.Adam(
        model.D_B.parameters(),
        lr=lr_D,
        betas=betas
    )

    return optimizer_G, optimizer_D_A, optimizer_D_B

# scheduler_G.step()
# scheduler_D_A.step()
# scheduler_D_B.step()