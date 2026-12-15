from torchvision import transforms
from torchvision.transforms import InterpolationMode

def get_train_transform(image_size=128):
    resize_size = round(image_size * 286 / 256)

    transform = transforms.Compose([
        transforms.Resize((resize_size, resize_size), interpolation=InterpolationMode.BILINEAR),
        transforms.RandomCrop((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5)
        )
    ])
    return transform



def get_eval_transform(image_size=128):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5)
        )
    ])
    return transform

def tensor_to_image(tensor):
    image = tensor.detach().cpu()

    image = (image + 1) / 2

    image = image.clamp(0, 1)

    image = image.permute(1, 2, 0)

    return image.numpy()