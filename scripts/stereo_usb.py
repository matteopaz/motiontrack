"""Relay stereo pairs from the paired USB iPhone to the local stereo receiver."""
import argparse
import http.client
import os
import plistlib
import socket
import struct
import time
import uuid


def read_exact(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise EOFError("Phone disconnected")
    return data


def mux(stream, **request):
    payload = plistlib.dumps(dict(ClientVersionString="motiontrack", ProgName="motiontrack", **request))
    stream.write(struct.pack("<IIII", 16 + len(payload), 1, 8, 1) + payload)
    stream.flush()
    length, _, _, _ = struct.unpack("<IIII", read_exact(stream, 16))
    return plistlib.loads(read_exact(stream, length - 16))


def relay(serial, token):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(5)
        sock.connect("/var/run/usbmuxd")
        with sock.makefile("rwb") as stream:
            devices = mux(stream, MessageType="ListDevices")["DeviceList"]
            device = next((d for d in devices if d["Properties"].get("ConnectionType") == "USB"
                           and d["Properties"]["SerialNumber"] == serial), None)
            if device is None:
                raise ConnectionError("Waiting for USB iPhone")
            reply = mux(stream, MessageType="Connect", DeviceID=device["DeviceID"], PortNumber=socket.htons(8766))
            if reply.get("Number") != 0:
                raise ConnectionError("Waiting for Stereo Bridge")
            stream.write(token.encode() + b"\n")
            stream.flush()
            headers = {"Content-Type": "application/octet-stream", "X-Stereo-Token": token,
                       "X-Stereo-Stream": str(uuid.uuid4())}
            receiver = http.client.HTTPConnection("127.0.0.1", 8765, timeout=3)
            refocus = None
            try:
                while True:
                    size, = struct.unpack(">I", read_exact(stream, 4))
                    if not 16 <= size <= 4 * 1024 * 1024:
                        raise ValueError("Invalid frame size")
                    receiver.request("POST", "/api/stereo/frame", read_exact(stream, size), headers)
                    response = receiver.getresponse()
                    response.read()
                    count = response.getheader("X-Stereo-Refocus")
                    if refocus is not None and count is not None and count != refocus:
                        stream.write(bytes([1]))
                        stream.flush()
                    refocus = count
                    if response.status != 204:
                        raise ConnectionError(f"Receiver returned {response.status}")
            finally:
                receiver.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial")
    serial = parser.parse_args().serial
    token = os.environ["STEREO_TOKEN"]
    while True:
        try:
            relay(serial, token)
        except (OSError, EOFError, ValueError, http.client.HTTPException) as error:
            print(error, flush=True)
            time.sleep(1)
