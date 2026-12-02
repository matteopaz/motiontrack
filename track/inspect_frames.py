"""Turn what the phone sent into pictures: colour beside depth, with the edges of the depth picture drawn on
the colour one so any misalignment between the two shows.

    python track/inspect_frames.py live out.png                 one packet from the running bridge
    python track/inspect_frames.py session NAME [--every 30]    a sheet of frames from recordings/track/NAME
    python track/inspect_frames.py session NAME --fits FILE     also draw the fitted hand (from replay.mjs --fits)

Needs numpy and Pillow (the .venv-bc environment has both).
"""
import argparse
import io
import json
import struct
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
BONES = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12], [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [17, 0]]


def unpack(packet):
    """(metadata, colour image, depth in metres or None) from one packet."""
    size = struct.unpack_from('>I', packet)[0]
    meta = json.loads(packet[4:4 + size])
    start = 8 + size
    end = start + struct.unpack_from('>I', packet, start - 4)[0]
    colour = Image.open(io.BytesIO(packet[start:end])).convert('RGB')
    depth = None
    if meta.get('mode') == 'depth':
        depth = np.frombuffer(packet, np.float16, meta['depthWidth'] * meta['depthHeight'], end)
        depth = depth.reshape(meta['depthHeight'], meta['depthWidth']).astype(np.float32)
    return meta, colour, depth


def packets(folder):
    """Every (receive time, packet) of a recording."""
    with open(folder / 'packets.bin', 'rb') as file:
        while header := file.read(12):
            time, size = struct.unpack('<dI', header)
            yield time, file.read(size)


def shade(depth, near=.15, far=.9):
    """Depth as a picture: near is bright yellow, far is dark blue, no reading is black."""
    t = np.clip((depth - near) / (far - near), 0, 1)
    t = np.where(np.isfinite(depth), t, 1)
    rgb = np.stack([255 * (1 - t), 220 * (1 - t) ** 2 + 30 * (1 - t), 255 * t * (1 - t) * 2 + 60 * (1 - t)], -1)
    rgb[~np.isfinite(depth)] = 0
    return Image.fromarray(rgb.astype(np.uint8))


def side_by_side(meta, colour, depth, landmarks=None, caption='', fitted=None):
    panels = [colour.copy()]
    if depth is not None:
        valid = np.isfinite(depth)
        filled = np.where(valid, depth, 9.)
        # A step of more than 4 cm between neighbours is an edge of something.
        edge = (np.abs(np.diff(filled, axis=1, prepend=filled[:, :1])) > .04) | (np.abs(np.diff(filled, axis=0, prepend=filled[:1])) > .04)
        overlay = np.asarray(panels[0].resize(depth.shape[::-1])).copy()
        overlay[edge] = (255, 40, 40)
        panels[0] = Image.fromarray(overlay)
        panels.append(shade(depth))
    for panel in panels:
        if landmarks:
            draw = ImageDraw.Draw(panel)
            w, h = panel.size
            for chain in BONES:
                draw.line([(landmarks[i][0] * w, landmarks[i][1] * h) for i in chain], fill=(255, 255, 255), width=2)
        if fitted:
            # The fitted joints, projected with the colour camera's calibration: yellow, with dots at the joints.
            draw = ImageDraw.Draw(panel)
            c = meta['color']
            scale = panel.width / c['width']
            spots = [((c['fx'] * x / z + c['cx'] + .5) * scale, (c['fy'] * y / z + c['cy'] + .5) * scale) for x, y, z in fitted]
            for chain in BONES:
                draw.line([spots[i] for i in chain], fill=(255, 220, 0), width=2)
            for x, y in spots:
                draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(255, 120, 0))
    sheet = Image.new('RGB', (sum(p.width for p in panels), panels[0].height + 22), (18, 22, 19))
    x = 0
    for panel in panels:
        sheet.paste(panel, (x, 22))
        x += panel.width
    ImageDraw.Draw(sheet).text((6, 4), caption, fill=(240, 240, 235))
    return sheet


def describe(meta, depth):
    text = f"{meta.get('mode', 'stereo')} {meta.get('model', '')}"
    if depth is not None:
        valid = np.isfinite(depth)
        text += f" depth {depth.shape[1]}x{depth.shape[0]} valid {100 * valid.mean():.0f}%"
        if valid.any():
            text += f" range {np.nanmin(depth):.2f}-{np.nanmax(depth):.2f} m, centre {depth[depth.shape[0] // 2, depth.shape[1] // 2]:.2f} m"
    if meta.get('gravity'):
        text += ' gravity ' + ' '.join(f'{v:+.2f}' for v in meta['gravity'])
    return text


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', choices=['live', 'session'])
    parser.add_argument('name')
    parser.add_argument('--every', type=int, default=30)
    parser.add_argument('--fits')
    parser.add_argument('--only', type=int, nargs='*', help='frame numbers to draw instead of every Nth')
    parser.add_argument('--port', type=int, default=8010)
    args = parser.parse_args()
    if args.source == 'live':
        meta, colour, depth = unpack(urllib.request.urlopen(f'http://127.0.0.1:{args.port}/api/packet').read())
        print(json.dumps({k: v for k, v in meta.items()}, indent=1))
        print(describe(meta, depth))
        side_by_side(meta, colour, depth, caption=describe(meta, depth)).save(args.name)
    else:
        folder = ROOT / 'recordings' / 'track' / args.name
        results = {}
        if (folder / 'results.jsonl').exists():
            for line in open(folder / 'results.jsonl'):
                row = json.loads(line)
                results[round(row['t'], 3)] = row
        fits = {round(fit['t'], 3): fit for fit in json.load(open(args.fits))} if args.fits else {}
        out = folder / ('fits' if fits else 'frames')
        out.mkdir(exist_ok=True)
        count = 0
        for index, (_, packet) in enumerate(packets(folder)):
            if (index not in args.only) if args.only else (index % args.every):
                continue
            meta, colour, depth = unpack(packet)
            row = results.get(round(meta['timestampMs'], 3), {})
            fit = fits.get(round(meta['timestampMs'], 3))
            angles = fit['raw'] if fit else row.get('raw')
            caption = f"#{index} step {row.get('step')} {row.get('phase', '')} " + (
                f"{fit['status']} seen {fit.get('seen')} off {1000 * (fit.get('off') or 0):.0f} mm" if fit else f"tracked {row.get('tracked')}") + (
                f" roll {angles['roll']:+.0f} pitch {angles['pitch']:+.0f} yaw {angles['yaw']:+.0f}" if angles else '')
            side_by_side(meta, colour, depth, row.get('landmarks'), caption, fit and fit['joints']).save(out / f'{index:05d}.jpg', quality=80)
            count += 1
        print(f'{count} pictures in {out}')
