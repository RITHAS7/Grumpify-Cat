import random
import torch


class ImagePool:

    def __init__(self, pool_size=50):
        self.pool_size = pool_size
        self.images = []

    def query(self, images):
        images = images.detach()

        if self.pool_size == 0:
            return images

        return_images = []

        for image in images:
            image = image.unsqueeze(0)

            if len(self.images) < self.pool_size:
                self.images.append(image)
                return_images.append(image)
            else:
                if random.random() > 0.5:
                    i = random.randrange(len(self.images))
                    tmp = self.images[i].clone()
                    self.images[i] = image.clone()
                    return_images.append(tmp)
                else:
                    return_images.append(image)

        return torch.cat(return_images, 0)
