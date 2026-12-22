import torch
from torch import nn

def discriminator_lsgan_loss(real_scores, fake_scores):
    return 0.5 * (nn.MSELoss()(real_scores, torch.ones_like(real_scores)) + nn.MSELoss()(fake_scores, torch.zeros_like(fake_scores)))


def generator_lsgan_loss(fake_scores):
    return nn.MSELoss()(fake_scores, torch.ones_like(fake_scores))


def cycle_consistency_loss(
    reconstructed_a,
    real_a,
    reconstructed_b,
    real_b
):
    loss_cycle_a = nn.L1Loss()(reconstructed_a, real_a)
    loss_cycle_b = nn.L1Loss()(reconstructed_b, real_b)

    return loss_cycle_a, loss_cycle_b


def identity_loss(
    identity_a,
    real_a,
    identity_b,
    real_b
):
    loss_identity_a = nn.L1Loss()(identity_a, real_a)
    loss_identity_b = nn.L1Loss()(identity_b, real_b)

    return loss_identity_a, loss_identity_b


def compute_generator_losses(
    G_AB,
    G_BA,
    D_A,
    D_B,
    real_a,
    real_b,
    lambda_cycle=10.0,
    lambda_identity=5.0
):
    fake_b = G_AB(real_a)
    fake_a = G_BA(real_b)

    loss_adv_ab = generator_lsgan_loss(D_B(fake_b))
    loss_adv_ba = generator_lsgan_loss(D_A(fake_a))
  
    reconstructed_a = G_BA(fake_b)
    reconstructed_b = G_AB(fake_a)

    loss_cycle_a, loss_cycle_b = cycle_consistency_loss(reconstructed_a, real_a, reconstructed_b, real_b)

    identity_a = G_BA(real_a)
    identity_b = G_AB(real_b)

    loss_identity_a, loss_identity_b = identity_loss(identity_a, real_a, identity_b, real_b)

    loss_G = loss_adv_ab + loss_adv_ba + lambda_cycle * (loss_cycle_a + loss_cycle_b) + lambda_identity * (loss_identity_a + loss_identity_b)

    return {
    "loss_G": loss_G,

    "loss_adv_ab": loss_adv_ab,
    "loss_adv_ba": loss_adv_ba,

    "loss_cycle_a": loss_cycle_a,
    "loss_cycle_b": loss_cycle_b,

    "loss_identity_a": loss_identity_a,
    "loss_identity_b": loss_identity_b,

    "fake_a": fake_a,
    "fake_b": fake_b,

    "reconstructed_a": reconstructed_a,
    "reconstructed_b": reconstructed_b,

    "identity_a": identity_a,
    "identity_b": identity_b
}

