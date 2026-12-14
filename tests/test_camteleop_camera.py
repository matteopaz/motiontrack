"""A CamTeleop pair's header turned into the header and packet our receiver and viewer take (no images decoded)."""
import json
import math
import struct

import pytest

import camteleop_camera
from camteleop_camera import camera, layout, metadata, packet, steady
from stereo_server import validate_packet

WIDE = 'AVCaptureDeviceTypeBuiltInWideAngleCamera'
ULTRAWIDE = 'AVCaptureDeviceTypeBuiltInUltraWideCamera'
# A quarter turn about the camera's axis, so that a row and column mix-up shows.
TURN = [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]


def pair(width=1920, height=1080, wide_fx=1400., ultrawide_fx=747., rotation=None, t=(-19.2, 0., 0.), **extra):
    view = lambda fx: dict(K=[[fx, 0., width / 2], [0., fx, height / 2], [0., 0., 1.]], width=width, height=height,
                           format=875704422, pts=[123456, 600], strides=[width, width], planeRows=[height, height // 2])
    rotation = rotation or [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    return dict(model='iPhone17,3', cameras=[WIDE, ULTRAWIDE], virtualCamera='AVCaptureDeviceTypeBuiltInDualWideCamera',
                targetFPS=60, T_1_from_0_mm=[row + [t[i]] for i, row in enumerate(rotation)],
                views=[view(wide_fx), view(ultrawide_fx)], sequence=7, pairing='av_synchronizer', codec='h264-annexb',
                encodedBytes=[1000, 900], captureToPacketMs=21.5, pitchDeg=3., **extra)


def test_a_1080p_pair_is_described_as_stereo_bridge_would():
    header = metadata(pair())
    # Wide: the whole frame at 832 across.
    assert header['left'] == dict(width=832, height=468, fx=pytest.approx(1400 * 832 / 1920), fy=pytest.approx(1400 * 468 / 1080),
                                  cx=pytest.approx(960 * 832 / 1920 - .5), cy=pytest.approx(540 * 468 / 1080 - .5), camera='wide')
    # Ultrawide: brought to 1280 across, then the centre 832 x 468 cut out, so it keeps that focal length.
    assert header['right'] == dict(width=832, height=468, fx=pytest.approx(747 * 2 / 3), fy=pytest.approx(747 * 2 / 3),
                                   cx=pytest.approx(640 - 224 - .5), cy=pytest.approx(360 - 126 - .5), camera='ultrawide')
    assert header['translationMeters'] == pytest.approx([.0192, 0, 0])
    assert header['timestampMs'] == pytest.approx(1000 * 123456 / 600)
    assert header['source'] == 'live' and header['captureToUploadMs'] == 21.5


def test_a_1280_capture_is_left_at_its_own_resolution():
    # What Stereo Bridge itself does with its 1280 x 720 frames (encode in ios/StereoBridge.swift at the tag demo-setup-2026-12-02).
    assert layout(1280, 720, False) == (832 / 1280, 468 / 720, (0, 0), (832, 468))
    assert layout(1280, 720, True) == (1., 1., (224, 126), (832, 468))
    view = pair(width=1280, height=720, ultrawide_fx=498.)['views'][1]
    assert camera(view, 'ultrawide')['fx'] == 498. and camera(view, 'ultrawide')['cx'] == 640 - 224 - .5


def test_the_other_lens_is_placed_from_apples_transform():
    # X_other = R X_wide + t: the other lens sits at -R^T t.
    header = metadata(pair(rotation=TURN, t=(3., -19., 1.)))
    assert header['translationMeters'] == pytest.approx([.019, .003, -.001])
    assert header['rightRotation'] == [0., -1., 0., 1., 0., 0., 0., 0., 1.]


def test_the_packet_is_one_our_receiver_accepts():
    jpeg = b'\xff\xd8 pixels \xff\xd9'
    body = packet(metadata(pair()), [jpeg, jpeg + jpeg])
    header = validate_packet(body)
    assert header['left']['camera'] == 'wide' and math.hypot(*header['translationMeters']) == pytest.approx(.0192)
    size, = struct.unpack_from('>I', body)
    assert json.loads(body[4:4 + size]) == header
    left, = struct.unpack_from('>I', body, 4 + size)
    assert body[8 + size:8 + size + left] == jpeg and body[8 + size + left:] == jpeg + jpeg


def test_focal_lengths_are_held_until_they_have_really_moved():
    first = metadata(pair())
    held = [first['left'], first['right']]
    crept = metadata(pair(wide_fx=1400.6), held)  # 0.26 pixels of the picture sent
    assert crept['left'] is held[0] and crept['right'] is held[1]
    moved = metadata(pair(wide_fx=1403.), held)   # 1.3 pixels
    assert moved['left']['fx'] == pytest.approx(1403 * 832 / 1920)
    assert steady([dict(first['left'], width=640), first['right']], held)[0]['width'] == 640


def test_other_streams_are_refused():
    with pytest.raises(ValueError):
        metadata(dict(pair(), cameras=[ULTRAWIDE, WIDE]))
    with pytest.raises(ValueError):
        metadata(dict(pair(), views=pair()['views'][:1]))
    assert camteleop_camera.LENSES[WIDE] == 'wide'
