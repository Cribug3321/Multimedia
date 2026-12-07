"""DINOv2 image encoder shared by offline extraction and uploaded queries."""
from PIL import Image


def encode_image(model, image, side, pooling):
    import torch
    from torchvision.transforms.functional import normalize, to_tensor

    scale = side / max(image.size)
    shape = tuple(max(14, round(n * scale / 14) * 14) for n in image.size)
    resized = image.resize(shape, Image.Resampling.BICUBIC)
    pixels = normalize(to_tensor(resized), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    device = next(model.parameters()).device
    with torch.inference_mode():
        tokens = model(pixel_values=pixels.unsqueeze(0).to(device)).last_hidden_state
        if pooling == "cls":
            feature = tokens[:, 0]
        elif pooling == "gem":
            feature = tokens[:, 1:].clamp_min(1e-6).pow(3).mean(dim=1).pow(1/3)
        else:
            raise ValueError(f"Unknown pooling: {pooling}")
        return torch.nn.functional.normalize(feature, dim=1)[0].cpu().numpy()
