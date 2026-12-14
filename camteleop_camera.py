"""Camera frames from the CamTeleop phone app into our own viewer (the MediaPipe path).

CamTeleop (`cam-teleop/main.m`) sends pairs of H.264 frames
from the wide and ultrawide lenses at capture resolution over the USB cable. This reads them, turns every pair
into the packet our earlier app, Stereo Bridge, sent (two JPEGs and one JSON header; that app is in git history,
tag `demo-setup-2026-12-02`, `ios/StereoBridge.swift`), which is the format the viewer reads,
and posts it to a second copy of our receiver. The viewer, MediaPipe, our stereo depth and everything after
them are the ones the default page uses, unchanged.

It runs in the tracker's Python environment (`cam-teleop/.venv-track`), which has the video decoder:

    npm run stereo:camteleop      # a second stereo_server.py, 127.0.0.1:8775
    npm run camteleop:camera      # this file
    http://127.0.0.1:8000/panda.html?receiver=8775
"""
import argparse
import http.client
import json
import os
import struct
import sys
import time
import uuid
from pathlib import Path

CAMTELEOP = Path(os.environ.get('CAMTELEOP_DIR', Path(__file__).resolve().parent / 'cam-teleop'))
# What Stereo Bridge sent, so that the viewer is given the picture sizes and focal lengths it was tuned on:
# it captured about 1280 pixels across, shrinks the wide lens to 832 and cuts the ultrawide's centre 832 out at
# capture resolution, as JPEG at quality 0.86.
CAPTURE_WIDTH = 1280
JPEG_WIDTH = 832
JPEG_QUALITY = 86
# CamTeleop does not hold the focus, so its focal length and optical centre can creep from frame to frame, and the
# viewer starts its camera geometry and depth filter again whenever they change. The last ones sent are kept
# until one of them has moved this many pixels of the pictures sent.
HOLD_PIXELS = .5
LENSES = {'AVCaptureDeviceTypeBuiltInWideAngleCamera': 'wide', 'AVCaptureDeviceTypeBuiltInUltraWideCamera': 'ultrawide',
          'AVCaptureDeviceTypeBuiltInTelephotoCamera': 'telephoto'}


def nearest(value):
    return int(value + .5)


def layout(width, height, crop):
    """How a lens's picture is sent: (x scale, y scale, (left, top) cut off after scaling, (width, height) sent)."""
    base = min(1., CAPTURE_WIDTH / width)
    full = nearest(width * base), nearest(height * base)
    sent = min(JPEG_WIDTH, full[0])
    size = sent, nearest(sent * full[1] / full[0])
    if crop:
        return base, base, ((full[0] - size[0]) // 2, (full[1] - size[1]) // 2), size
    return size[0] / width, size[1] / height, (0, 0), size


def camera(view, name):
    """Our header's entry for one lens, from CamTeleop's (K is Apple's matrix, rows first, for the full frame)."""
    scale_x, scale_y, (left, top), (width, height) = layout(view['width'], view['height'], name == 'ultrawide')
    k = view['K']
    # Apple measures from the picture's corner; the viewer counts pixel centres from zero.
    return dict(width=width, height=height, fx=k[0][0] * scale_x, fy=k[1][1] * scale_y,
                cx=k[0][2] * scale_x - left - .5, cy=k[1][2] * scale_y - top - .5, camera=name)


def steady(cameras, held):
    """`held` when no focal length or centre has moved HOLD_PIXELS from it, otherwise `cameras`."""
    if held and all(old['width'] == new['width'] and old['height'] == new['height'] and old['camera'] == new['camera']
                    and all(abs(old[key] - new[key]) < HOLD_PIXELS for key in ('fx', 'fy', 'cx', 'cy'))
                    for old, new in zip(held, cameras)):
        return held
    return cameras


def metadata(meta, held=None):
    """Stereo Bridge's JSON header for one CamTeleop pair. `held`: the [left, right] entries of the pair before."""
    views, names = meta.get('views'), [LENSES.get(name) for name in meta.get('cameras', ())]
    if not isinstance(views, list) or len(views) != 2 or names[:1] != ['wide'] or names[1:] not in (['ultrawide'], ['telephoto']):
        raise ValueError('Expected the wide lens and one other rear lens.')
    left, right = steady([camera(view, name) for view, name in zip(views, names)], held)
    # T_1_from_0_mm is Apple's X_other = R X_wide + t in millimetres, as three rows of four. Our header carries
    # the other lens's centre seen from the wide lens, in metres, and R.
    rows = meta['T_1_from_0_mm']
    centre = [-sum(rows[r][c] * rows[r][3] for r in range(3)) / 1000 for c in range(3)]
    value, scale = views[0]['pts']
    return dict(model='CamTeleop app', hardwareIdentifier=str(meta.get('model', '')), left=left, right=right,
                translationMeters=centre, rightRotation=[rows[r][c] for r in range(3) for c in range(3)],
                timestampMs=1000 * value / scale, captureToUploadMs=meta.get('captureToPacketMs'), source='live',
                calibrationSource='Factory camera intrinsics and baseline, from the CamTeleop app')


def packet(header, jpegs):
    """The bytes stereo_server.py takes: the header's length, the header, the first JPEG's length, both JPEGs."""
    body = json.dumps(header, separators=(',', ':')).encode()
    return struct.pack('>I', len(body)) + body + struct.pack('>I', len(jpegs[0])) + jpegs[0] + jpegs[1]


def jpeg(image, view, name):
    """One lens's full frame (blue, green, red) as the JPEG that goes with camera(view, name)."""
    import cv2
    scale_x, scale_y, (left, top), (width, height) = layout(view['width'], view['height'], name == 'ultrawide')
    if name == 'ultrawide':
        if scale_x != 1:
            image = cv2.resize(image, (nearest(view['width'] * scale_x), nearest(view['height'] * scale_y)),
                               interpolation=cv2.INTER_AREA)
        image = image[top:top + height, left:left + width]
    else:
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    done, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not done:
        raise ValueError('A frame could not be written as JPEG.')
    return data.tobytes()


class Decoder:
    """The two H.264 streams of one USB connection. Every frame must pass through: each builds on the one before."""

    def __init__(self):
        import av
        from av.codec.hwaccel import HWAccel
        self.av = av
        self.eyes = [av.CodecContext.create('h264', 'r', hwaccel=HWAccel('videotoolbox')) for _ in range(2)]

    def images(self, meta, units):
        if meta.get('codec') != 'h264-annexb':
            raise ValueError('Start CamTeleop without --raw: only its H.264 stream is read here.')
        images = []
        for eye, view, unit in zip(self.eyes, meta['views'], units):
            encoded = self.av.Packet(bytes(unit))
            encoded.pts = encoded.dts = meta['sequence']
            frames = eye.decode(encoded)
            if len(frames) != 1 or (frames[0].width, frames[0].height) != (view['width'], view['height']):
                raise ValueError('The decoder did not return this pair.')
            images.append(frames[0].to_ndarray(format='bgr24'))
        return images


def relay(stream, pair_parts, post, fps, report=print):
    """Read CamTeleop pairs from `stream` until it ends, handing at most `fps` packets a second to post()."""
    decoder, held, sent_at, seen, sent, since = Decoder(), None, -1., 0, 0, time.monotonic()
    while True:
        meta, _, parts = pair_parts(stream)
        images = decoder.images(meta, list(parts))
        now = time.monotonic()
        seen += 1
        if now - sent_at >= 1 / fps - .002:
            header = metadata(meta, held)
            held = [header['left'], header['right']]
            names = [header['left']['camera'], header['right']['camera']]
            post(packet(header, [jpeg(image, view, name) for image, view, name in zip(images, meta['views'], names)]))
            sent_at = now
            sent += 1
        if now - since >= 5:
            report(f'{seen / (now - since):.0f} pairs a second from the phone, {sent / (now - since):.0f} sent on', flush=True)
            seen, sent, since = 0, 0, now


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--receiver', type=int, default=8775, help='port of the stereo_server.py that takes the frames')
    parser.add_argument('--serial', help='the iPhone to read, when more than one is plugged in')
    parser.add_argument('--fps', type=float, default=30, help='most pairs passed on per second')
    args = parser.parse_args()
    sys.path.insert(0, str(CAMTELEOP))
    from receive import pair_parts, usb  # cam-teleop's own reader of its phone app's USB stream
    headers = {'Content-Type': 'application/octet-stream'}
    if os.environ.get('STEREO_TOKEN'):
        headers['X-Stereo-Token'] = os.environ['STEREO_TOKEN']
    last = None
    while True:
        receiver = http.client.HTTPConnection('127.0.0.1', args.receiver, timeout=3)
        stamped = {**headers, 'X-Stereo-Stream': str(uuid.uuid4())}

        def post(body):
            receiver.request('POST', '/api/stereo/frame', body, stamped)
            response = receiver.getresponse()
            response.read()
            if response.status != 204:
                raise ConnectionError(f'The receiver on port {args.receiver} answered {response.status}.')

        try:
            with usb(args.serial) as stream:
                print('Reading CamTeleop over USB.', flush=True)
                last = None
                relay(stream, pair_parts, post, args.fps)
        except (OSError, EOFError, ValueError, http.client.HTTPException) as error:
            if str(error) != last:
                print(error, flush=True)
                last = str(error)
            time.sleep(1)
        finally:
            receiver.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
