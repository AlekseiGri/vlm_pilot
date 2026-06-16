#!/usr/bin/env python3
"""
Test the "brain" without the robot: sends an image to the local server and prints the command.

Usage:
    python test_infer.py path/to/photo.jpg
"""
import base64
import sys

import requests

SERVER = "http://localhost:8000/infer"


def main():
    if len(sys.argv) < 2:
        print("Usage: python test_infer.py <image.jpg>")
        sys.exit(1)
    with open(sys.argv[1], "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    r = requests.post(SERVER, json={"image_b64": b64}, timeout=120)
    r.raise_for_status()
    print(r.json())


if __name__ == "__main__":
    main()
