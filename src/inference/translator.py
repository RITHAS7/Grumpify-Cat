import torch
import numpy as np
from PIL import Image

from src.models.generator import ResNetGenerator
from src.data.transforms import (
    get_eval_transform,
    tensor_to_image
)

class CycleGANTranslator:
    def __init__(
        self,
        checkpoint_path,
        device=None,
        exported=False
    ):
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=exported
        )

        self.image_size = checkpoint["config"]["data"]["image_size"]
        self.transform = get_eval_transform(image_size=self.image_size)
        
        self.G_AB = ResNetGenerator(
            in_channels=checkpoint["config"]["model"]["input_channels"],
            out_channels=checkpoint["config"]["model"]["output_channels"],
            base_channels=checkpoint["config"]["model"]["base_channels"],
            num_residual_blocks=checkpoint["config"]["model"]["num_residual_blocks"]
        )

        self.G_BA = ResNetGenerator(
            in_channels=checkpoint["config"]["model"]["input_channels"],
            out_channels=checkpoint["config"]["model"]["output_channels"],
            base_channels=checkpoint["config"]["model"]["base_channels"],
            num_residual_blocks=checkpoint["config"]["model"]["num_residual_blocks"]
        )

        state_dict = checkpoint["model"]

        weights_ab = {
            key.removeprefix("G_AB."): value
            for key, value in state_dict.items()
            if key.startswith("G_AB.")
        }

        weights_ba = {
            key.removeprefix("G_BA."): value
            for key, value in state_dict.items()
            if key.startswith("G_BA.")
        }

        self.G_AB.load_state_dict(weights_ab)

        self.G_BA.load_state_dict(weights_ba)

        self.G_AB.to(self.device).eval()
        self.G_BA.to(self.device).eval()

    def _preprocess(self, image):
        return self.transform(image.convert("RGB")).unsqueeze(0)

    def _postprocess(self, tensor):
        array = tensor_to_image(tensor.squeeze(0))
        array = np.round(array * 255).astype(np.uint8)

        return Image.fromarray(array)
       
    @torch.inference_mode()
    def translate_tensor(self, image, direction):
        image = image.to(self.device)

        if direction == "A2B":
            generated = self.G_AB(image)
        elif direction == "B2A":
            generated = self.G_BA(image)
        else:
            raise ValueError("Invalid direction. Use 'A2B' or 'B2A'.")

        return generated


    @torch.inference_mode()
    def reconstruct_tensor(self, image, domain):
        if domain == "A":
            reconstructed = self.G_BA(self.G_AB(image.to(self.device)))
        elif domain == "B":
            reconstructed = self.G_AB(self.G_BA(image.to(self.device)))
        else:
            raise ValueError("Invalid domain. Use 'A' or 'B'.")

        return reconstructed

    @torch.inference_mode()
    def identity_tensor(self, image, domain):
        if domain == "A":
            identity = self.G_BA(image.to(self.device))
        elif domain == "B":
            identity = self.G_AB(image.to(self.device))
        else:
            raise ValueError("Invalid domain. Use 'A' or 'B'.")

        return identity

    def translate_image(self, image, direction):
        tensor_image = self._preprocess(image)
    
        translated_tensor = self.translate_tensor(
            tensor_image, direction
        )
    
        return self._postprocess(translated_tensor)

    def reconstruct_image(self, image, domain):
        tensor_image = self._preprocess(image)
        
        reconstructed_tensor = self.reconstruct_tensor(
            tensor_image, domain
        )
        
        return self._postprocess(reconstructed_tensor)

    def identity_image(self, image, domain):
        tensor_image = self._preprocess(image)
        
        identity_image = self.identity_tensor(
            tensor_image, domain
        )
        
        return self._postprocess(identity_image)