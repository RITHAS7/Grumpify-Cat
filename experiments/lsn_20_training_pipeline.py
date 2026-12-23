

# from itertools import chain

# import torch


# optimizer_G = torch.optim.Adam(
#         chain(
#             model.G_AB.parameters(),
#             model.G_BA.parameters()
#         ),
#         lr=0.0002,
#         betas=(0.5, 0.999)
#     )

#     optimizer_D_A = torch.optim.Adam(
#         model.D_A.parameters(),
#         lr=0.0002,
#         betas=(0.5, 0.999)
#     )

#     optimizer_D_B = torch.optim.Adam(
#         model.D_B.parameters(),
#         lr=0.0002,
#         betas=(0.5, 0.999)
#     )

#     def lr_multiplier(epoch, total_epochs, decay_start):

#         if epoch <= decay_start:
#             return 1.0

#         return max(
#             0.0,
#             (total_epochs - epoch)
#             / (total_epochs - decay_start)
#         )

#     scheduler_G = torch.optim.lr_scheduler.LambdaLR(
#         optimizer_G,
#         lr_lambda=lambda epoch: lr_multiplier(
#             epoch,
#             total_epochs,
#             decay_start
#         )
#     )


import yaml

config_path = "configs/grumpifycat.yaml"

with open(config_path, "r") as file:
    config = yaml.safe_load(file)

image_size = config["data"]["image_size"]

lambda_cycle = config["training"]["lambda_cycle"]