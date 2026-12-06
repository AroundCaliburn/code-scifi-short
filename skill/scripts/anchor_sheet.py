"""Arrange PNG/JPEG anchor frames into a labeled comparison sheet."""

import argparse
from operator import index
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


BACKGROUND = (19, 23, 29)
CELL_BACKGROUND = (32, 38, 46)
LABEL_COLOR = (239, 243, 248)
TAG_COLOR = (163, 208, 255)
LABEL_PAD = 6


def _load_image(source):
    if isinstance(source, Image.Image):
        return ImageOps.exif_transpose(source).convert("RGBA")
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("RGBA")


def make_anchor_sheet(
    images, labels=None, *, frame_tag=None, columns=None, cell_size=None, gap=12
):
    """Return an RGB comparison sheet from paths or Pillow images.

    The default is one row, with filenames used as labels for path inputs.
    Explicit cell_size is the maximum (width, height) for each image. Images
    keep their aspect ratio and are never enlarged. The frame tag is shown
    once in a header, and each label is shown above its frame.
    """
    sources = list(images)
    if not sources:
        raise ValueError("at least one image is required")
    if labels is None:
        labels = [
            "" if isinstance(source, Image.Image) else Path(source).stem
            for source in sources
        ]
    else:
        labels = list(labels)
    if len(labels) != len(sources):
        raise ValueError("the number of labels must match the number of images")
    captions = labels if frame_tag is None else [*labels, frame_tag]
    if any(not isinstance(label, str) or "\n" in label or "\r" in label for label in captions):
        raise ValueError("labels and the frame tag must be single-line strings")

    columns = len(sources) if columns is None else index(columns)
    gap = index(gap)
    if columns < 1 or gap < 0:
        raise ValueError("columns must be positive and gap must be nonnegative")
    columns = min(columns, len(sources))
    rows = (len(sources) + columns - 1) // columns

    frames = [_load_image(source) for source in sources]
    if cell_size is None:
        image_width = max(frame.width for frame in frames)
        image_height = max(frame.height for frame in frames)
    else:
        image_width, image_height = (index(value) for value in cell_size)
        if min(image_width, image_height) < 1:
            raise ValueError("cell_size must contain two positive dimensions")

    font = ImageFont.load_default()
    caption_width = max(font.getbbox(label)[2] for label in labels)
    cell_width = max(image_width, caption_width + 2 * LABEL_PAD) if any(labels) else image_width
    caption_height = font.getbbox("Ag")[3] + 2 * LABEL_PAD
    label_height = caption_height if any(labels) else 0
    tag_height = caption_height if frame_tag else 0
    cell_height = image_height + label_height
    sheet_width = columns * cell_width + (columns + 1) * gap
    if frame_tag:
        sheet_width = max(sheet_width, font.getbbox(frame_tag)[2] + 2 * (gap + LABEL_PAD))
    sheet_height = rows * cell_height + (rows + 1) * gap + tag_height
    sheet = Image.new("RGB", (sheet_width, sheet_height), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    if frame_tag:
        draw.text((gap + LABEL_PAD, gap + LABEL_PAD), frame_tag, font=font, fill=TAG_COLOR)

    for i, (frame, label) in enumerate(zip(frames, labels)):
        row, column = divmod(i, columns)
        left = gap + column * (cell_width + gap)
        top = tag_height + gap + row * (cell_height + gap)
        draw.rectangle(
            (left, top, left + cell_width - 1, top + cell_height - 1),
            fill=CELL_BACKGROUND,
        )
        if label:
            draw.text((left + LABEL_PAD, top + LABEL_PAD), label, font=font, fill=LABEL_COLOR)

        frame.thumbnail((image_width, image_height), Image.Resampling.LANCZOS)
        x = left + (cell_width - frame.width) // 2
        y = top + label_height + (image_height - frame.height) // 2
        sheet.paste(frame, (x, y), frame)
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path, help="input frames in reading order")
    parser.add_argument("--out", required=True, type=Path, help="output PNG or JPEG")
    parser.add_argument("--labels", nargs="+", help="one label per input frame")
    parser.add_argument("--frame-tag", help="optional frame identifier, e.g. f200")
    parser.add_argument("--columns", type=int, help="number of columns; default is one row")
    parser.add_argument("--cell-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    args = parser.parse_args()
    try:
        sheet = make_anchor_sheet(
            args.images, args.labels, frame_tag=args.frame_tag,
            columns=args.columns, cell_size=args.cell_size,
        )
        sheet.save(args.out)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
