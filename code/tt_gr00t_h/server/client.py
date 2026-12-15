"""Standard-library client for the action server: build a /predict body from image files and a state JSON, GET and
POST JSON.

    python -m tt_gr00t_h.server.client --url http://127.0.0.1:20000 \
        code/tt_gr00t_h/samples/ucb_565_00060.json
"""

from __future__ import annotations

import argparse
import base64
import json
import urllib.error
import urllib.request
from pathlib import Path


def build_request(images: dict[str, str | Path], state: dict[str, list[float]], instruction: str,
                  seed: int | None = None) -> dict:
    body = {"images": {cam: base64.b64encode(Path(p).read_bytes()).decode() for cam, p in images.items()},
            "state": {k: [float(x) for x in v] for k, v in state.items()}, "instruction": instruction}
    if seed is not None:
        body["seed"] = int(seed)
    return body


def build_sample_request(sample_json: str | Path, seed: int | None = None) -> dict:
    """A /predict body from a sample's JSON (images relative to it, state, instruction)."""
    path = Path(sample_json)
    s = json.loads(path.read_text())
    images = {cam: path.parent / name for cam, name in s["images"].items()}
    return build_request(images, s["state"], s["instruction"], s.get("seed") if seed is None else seed)


def _send(req: urllib.request.Request, timeout: float) -> tuple[int, dict]:
    """(HTTP status, JSON body); (0, {"error": ...}) when nothing answered, so a caller can poll a starting server."""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except json.JSONDecodeError:
            return e.code, {"error": str(e)}
    except (urllib.error.URLError, OSError) as e:
        return 0, {"error": f"{type(e).__name__}: {e}"}


def get(base: str, path: str, timeout: float = 10.0) -> tuple[int, dict]:
    return _send(urllib.request.Request(base.rstrip("/") + path), timeout)


def post(base: str, path: str, body: dict, timeout: float = 600.0) -> tuple[int, dict]:
    req = urllib.request.Request(base.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    return _send(req, timeout)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sample", type=Path, help="JSON with images (camera -> file), state and instruction")
    ap.add_argument("--url", default="http://127.0.0.1:20000")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    code, out = post(a.url, "/predict", build_sample_request(a.sample, a.seed))
    for k, v in (out.get("actions") or {}).items():
        out["actions"][k] = v[:1] + ["..."]
    print(code, json.dumps(out))


if __name__ == "__main__":
    main()
