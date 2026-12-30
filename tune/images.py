def decode_image(source):
    from PIL import Image, ImageOps

    Image.MAX_IMAGE_PIXELS = 16_000_000
    try:
        with Image.open(source, formats=["JPEG", "PNG"]) as image:
            if image.width * image.height > Image.MAX_IMAGE_PIXELS or getattr(image, "n_frames", 1) != 1:
                raise ValueError()
            image.load()
            normalized = ImageOps.exif_transpose(image).convert("RGB")
            normalized.thumbnail((640, 640))
            normalized.info.clear()
            return normalized
    except (OSError, ValueError, Image.DecompressionBombError):
        raise ValueError("Upload a still JPEG or PNG within the image dimensions limit.") from None
