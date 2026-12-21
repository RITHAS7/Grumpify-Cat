import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from src.models.blocks import init_weights
from experiments.lsn_15_gan_fundamentals import (
    discriminator_bce_loss,
    generator_nonsaturating_loss
)
from torchvision.utils import save_image

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

mnist_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)

train_loader = DataLoader(mnist_dataset, batch_size=128, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)

fig, axes = plt.subplots(4, 4, figsize=(8, 4))

for real_samples, _ in train_loader:
    for i in range(4):
        for j in range(4):
            axes[i, j].imshow(real_samples[i * 4 + j][0], cmap='gray')
            axes[i, j].axis('off')
    break
    
# plt.show()

class Generator(nn.Module):
    def __init__(self, latent_dim=100):
        super().__init__()

        self.latent_dim = latent_dim

        self.model = nn.Sequential(
            nn.Linear(latent_dim, 128 * 7 * 7, bias=False),
            nn.BatchNorm1d(128 * 7 * 7),
            nn.ReLU(),
            nn.Unflatten(1, (128, 7, 7)),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1, bias=True),
            nn.Tanh()
        )

    def forward(self, z):
        return self.model(z)


# G = Generator(latent_dim=100)

# z = torch.randn(8, 100)

# fake_images = G(z)

# print(fake_images.shape)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.model = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 1)
        )

    def forward(self, x):
        return self.model(x)

# D = Discriminator()

# images = torch.randn(8, 1, 28, 28)

# logits = D(images)

# print(logits.shape)

def init_gan_weights(module):
    init_weights(module)

    if isinstance(
        module,
        (nn.BatchNorm1d, nn.BatchNorm2d)
    ):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)

def train_discriminator(
    G,
    D,
    optimizer_D,
    real_images,
    z
):
    optimizer_D.zero_grad()
    with torch.no_grad():
        fake_samples = G(z)

    real_logits = D(real_images)
    fake_logits = D(fake_samples)

    d_loss = discriminator_bce_loss(real_logits, fake_logits)
    d_loss.backward()

    optimizer_D.step()

    return d_loss.item()

def train_generator(
    G,
    D,
    optimizer_G,
    z
):
    optimizer_G.zero_grad()

    for param in D.parameters():
        param.requires_grad = False

    fake_samples = G(z)

    fake_logits = D(fake_samples)

    g_loss = generator_nonsaturating_loss(fake_logits)

    g_loss.backward()

    optimizer_G.step()

    for param in D.parameters():
        param.requires_grad = True

    return g_loss.item()

def train_one_epoch(
    G,
    D,
    train_loader,
    optimizer_G,
    optimizer_D,
    latent_dim,
    device
):
    G.train()
    D.train()

    total_d_loss = 0.0
    total_g_loss = 0.0

    for real_images, _ in train_loader:
        real_images = real_images.to(device)

        batch_size = real_images.size(0)

        z = torch.randn(batch_size, latent_dim, device=device)

        d_loss = train_discriminator(G, D, optimizer_D, real_images, z)

        z = torch.randn(batch_size, latent_dim, device=device)

        g_loss = train_generator(G, D, optimizer_G, z)

        total_d_loss += d_loss
        total_g_loss += g_loss

    avg_d_loss = total_d_loss / len(train_loader)
    avg_g_loss = total_g_loss / len(train_loader)

    return avg_d_loss, avg_g_loss

def save_generated_samples(
    G,
    fixed_noise,
    output_path
):
    previous_training_mode = G.training

    G.eval()

    with torch.no_grad():
        generated_samples = G(fixed_noise)

    generated_samples = ((generated_samples + 1) / 2.0).clamp(0, 1)

    save_image(generated_samples, output_path, nrow=8, normalize=False)

    G.train(previous_training_mode)

G = Generator(latent_dim=100)
D = Discriminator()

G.apply(init_gan_weights)
D.apply(init_gan_weights)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

G = G.to(device)
D = D.to(device)

optimizer_G = torch.optim.Adam(
    G.parameters(),
    lr=0.0002,
    betas=(0.5, 0.999)
)

optimizer_D = torch.optim.Adam(
    D.parameters(),
    lr=0.0001,
    betas=(0.5, 0.999)
)

latent_dim = 100
epochs = 10
g_losses = []
d_losses = []

fixed_noise = torch.randn(
    64, latent_dim, device=device
)

save_generated_samples(
    G,
    fixed_noise,
    "experiments/mnist_gan/initial_generated_samples.png"
)

for epoch in range(1, epochs + 1):
    d_loss, g_loss = train_one_epoch(
        G,
        D,
        train_loader,
        optimizer_G,
        optimizer_D,
        latent_dim,
        device
    )
    g_losses.append(g_loss)
    d_losses.append(d_loss)

    print(f"Epoch {epoch}: D Loss: {d_loss:.4f}, G Loss: {g_loss:.4f}")

    save_generated_samples(
        G,
        fixed_noise,
        f"experiments/mnist_gan/generated_samples_epoch_{epoch}.png"
    )

    if epoch % 10 == 0:
        checkpoint = {
            "epoch": epoch,

            "generator": G.state_dict(),
            "discriminator": D.state_dict(),

            "optimizer_G": optimizer_G.state_dict(),
            "optimizer_D": optimizer_D.state_dict(),

            "latent_dim": latent_dim,

            "fixed_noise": fixed_noise.cpu(),

            "g_losses": g_losses,
            "d_losses": d_losses
        }
        torch.save(checkpoint, "experiments/mnist_gan/checkpoints/mnist_gan.pth")


# G2 = Generator(latent_dim=100)
# G2.to(device)

# G2.load_state_dict(torch.load("checkpoints/mnist_gan.pth")["generator"])

# z1 = torch.randn(1, latent_dim, device=device)
# z2 = torch.randn(1, latent_dim, device=device)

# alphas = torch.linspace(
#     0, 1, 10, device=device
# ).reshape(10, 1)

# z = (1 - alphas) * z1 + alphas * z2

# # print(z.shape)

# save_image(
#     ((G2(z) + 1) / 2.0).clamp(0, 1),
#     "experiments/mnist_gan/latent_space_interpolation.png",
#     nrow=10,
#     normalize=False
# )

# Plot generator and discriminator losses
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(g_losses, label="Generator")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Generator Loss")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(d_losses, label="Discriminator")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Discriminator Loss")
plt.legend()

plt.tight_layout()
plt.show()