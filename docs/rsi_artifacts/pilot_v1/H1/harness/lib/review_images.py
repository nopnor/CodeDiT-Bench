"""Local, unscaled image crops for visual inspection. Pillow is optional."""


def native_roi_sheet(images, boxes, labels):
    """Return a Pillow RGB image containing a vertical stack of native crops.

    Inputs are Pillow images; boxes use exclusive right/bottom pixel bounds.
    Invalid or out-of-frame boxes raise instead of silently padding the image.
    Callers save/view the returned sheet. No file reads, decoding, or scoring.
    """
    from PIL import Image, ImageDraw

    images, boxes, labels = list(images), list(boxes), list(labels)
    if not images or len(images) != len(boxes) or len(images) != len(labels):
        raise ValueError("one box and label per image required")
    crops = []
    for im, box in zip(images, boxes):
        box = tuple(box)
        if len(box) != 4 or any(type(v) is not int for v in box):
            raise ValueError("boxes require four integer coordinates")
        left, top, right, bottom = box
        if not (0 <= left < right <= im.width and 0 <= top < bottom <= im.height):
            raise ValueError("crop outside image or empty")
        crops.append(im.crop(box).convert("RGB"))
    labels = [str(label) for label in labels]
    if any("\n" in label or "\r" in label for label in labels):
        raise ValueError("labels must be single-line")
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    bounds = [probe.textbbox((0, 0), label) for label in labels]
    bar = max(24, max(bottom - top for _, top, _, bottom in bounds) + 12)
    width = max(max(im.width for im in crops), max(right - left for left, _, right, _ in bounds)) + 16
    height = sum(im.height + bar + 8 for im in crops)
    sheet = Image.new("RGB", (width, height), (18, 22, 28))
    draw = ImageDraw.Draw(sheet)
    y = 0
    for crop, label, (left, top, _, _) in zip(crops, labels, bounds):
        draw.text((8 - left, y + 6 - top), label, fill=(230, 235, 240))
        sheet.paste(crop, (8, y + bar))
        y += bar + crop.height + 8
    return sheet
