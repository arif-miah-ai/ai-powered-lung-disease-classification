"""Validate image headers before decoding pixels; deliberately accepts PNG/JPEG only."""
import io
import warnings
from PIL import Image, UnidentifiedImageError
from .config import MAX_BYTES, MAX_PIXELS

class InvalidImage(ValueError):
    pass

def validate_image(data: bytes) -> dict:
    if not data or len(data) > MAX_BYTES:
        raise InvalidImage("Image must be nonempty and at most 10 MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as im:
                fmt = im.format
                w,h = im.size
                if fmt not in {"PNG","JPEG"}:
                    raise InvalidImage("Only PNG and JPEG image files are supported.")
                if w <= 0 or h <= 0 or w*h > MAX_PIXELS:
                    raise InvalidImage("Image exceeds the 20 megapixel limit.")
                if getattr(im,"n_frames",1) != 1:
                    raise InvalidImage("Animated or multi-frame images are unsupported.")
                # verify performs format-level checks without returning an image.
                im.verify()
            with Image.open(io.BytesIO(data)) as im:
                im.load()
    except InvalidImage:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError,
            Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InvalidImage("Unreadable, corrupt or unsupported image.") from exc
    return {"format":fmt,"width":w,"height":h}

def preview_image(data: bytes):
    validate_image(data)
    with Image.open(io.BytesIO(data)) as im:
        result=im.convert("RGB")
        result.thumbnail((850,850))
        return result
