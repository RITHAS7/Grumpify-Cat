import torch
import torch.nn as nn
import torch.nn.functional as F


def discriminator_bce_loss(real_logits, fake_logits):
    criterion = nn.BCEWithLogitsLoss()

    real_loss = criterion(real_logits, torch.ones_like(real_logits))
    fake_loss = criterion(fake_logits, torch.zeros_like(fake_logits))

    return real_loss + fake_loss

# print(discriminator_bce_loss(torch.tensor([[4, 5, 3]], dtype=torch.float32), torch.tensor([[-4, -5, -3]], dtype=torch.float32)))
# print(discriminator_bce_loss(torch.tensor([[-4, -5, -3]], dtype=torch.float32), torch.tensor([[4, 5, 3]], dtype=torch.float32)))
# print(discriminator_bce_loss(torch.tensor([[0, 0, 0]], dtype=torch.float32), torch.tensor([[0, 0, 0]], dtype=torch.float32)))

def generator_minimax_loss(fake_logits):
    return -1 * F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits))


def generator_nonsaturating_loss(fake_logits):
    return F.binary_cross_entropy_with_logits(fake_logits, torch.ones_like(fake_logits))

# s = torch.tensor(-5.0, requires_grad=True)

# loss = generator_minimax_loss(s)

# loss.backward()

# # print(s.grad)

# criterion = nn.MSELoss()

# loss_real = criterion(
#     real_scores,
#     torch.ones_like(real_scores)
# )

# loss_fake = criterion(
#     fake_scores,
#     torch.zeros_like(fake_scores)
# )

# d_loss = 0.5 * (loss_real + loss_fake)

# g_loss = criterion(
#     fake_scores,
#     torch.ones_like(fake_scores)
# )


def discriminator_lsgan_loss(real_scores, fake_scores):
    return 0.5 * (nn.MSELoss()(real_scores, torch.ones_like(real_scores)) + nn.MSELoss()(fake_scores, torch.zeros_like(fake_scores)))


def generator_lsgan_loss(fake_scores):
    return nn.MSELoss()(fake_scores, torch.ones_like(fake_scores))

# real_scores = torch.tensor([0.9, 1.1, 0.8])
# fake_scores = torch.tensor([0.1, -0.2, 0.3])

# print(discriminator_lsgan_loss(real_scores, fake_scores))
# print(generator_lsgan_loss(fake_scores))


# torch.manual_seed(42)

# G = nn.Linear(4, 3)

# D = nn.Linear(3, 1)

# optimizer_G = torch.optim.Adam(
#     G.parameters(),
#     lr=0.001
# )

# optimizer_D = torch.optim.Adam(
#     D.parameters(),
#     lr=0.001
# )

# z = torch.randn(8, 4)

# real_samples = torch.randn(8, 3) + 2

def train_discriminator(
    G,
    D,
    optimizer_D,
    real_samples,
    z
):
    optimizer_D.zero_grad()
    fake_samples = G(z)

    real_logits = D(real_samples)
    fake_logits = D(fake_samples.detach())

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


