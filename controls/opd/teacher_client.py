import json
import socket
import struct
import time


class TeacherClient:
    def __init__(self, socket_path, fast_json=False):
        self.socket_path = socket_path
        self.fast_json = fast_json

    def _round_trip(self, payload):
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.connect(self.socket_path)
        try:
            request = {**payload, "fast_json": True} if self.fast_json else payload
            body = json.dumps(request, allow_nan=False).encode("utf-8")
            conn.sendall(struct.pack("<Q", len(body)) + body)
            header = b""
            while len(header) < 8:
                chunk = conn.recv(8 - len(header))
                if not chunk:
                    raise ConnectionError("teacher closed the connection")
                header += chunk
            (length,) = struct.unpack("<Q", header)
            data = bytearray()
            while len(data) < length:
                chunk = conn.recv(min(1 << 20, length - len(data)))
                if not chunk:
                    raise ConnectionError("teacher closed mid-frame")
                data.extend(chunk)
        finally:
            conn.close()
        if self.fast_json:
            import orjson

            return orjson.loads(data)
        return json.loads(data)

    def request(self, payload, attempts=3):
        last_error = None
        for attempt in range(attempts):
            try:
                response = self._round_trip(payload)
                if not response.get("ok"):
                    raise RuntimeError(f"teacher scoring failed: {response.get('error')}")
                return response
            except (ConnectionError, OSError) as exc:
                last_error = exc
                if attempt < attempts - 1:
                    time.sleep(2 * (4**attempt))
        raise RuntimeError(f"teacher unreachable after {attempts} attempts: {last_error}")
