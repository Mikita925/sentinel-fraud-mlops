"""Example: another system (CRM, mobile app, onboarding flow) consumes the Sentinel API.

Usage:
    python backend/scripts/consume_api.py https://xxxx.trycloudflare.com
    python backend/scripts/consume_api.py https://sentinel-xxxx.azurewebsites.net frontend/data/sample_month7.csv
"""
import json
import sys
import urllib.request
import uuid


def get(url):
    return json.load(urllib.request.urlopen(url, timeout=30))


def post_json(url, data):
    req = urllib.request.Request(url, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=30))


def post_csv(url, path):
    b = uuid.uuid4().hex
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"batch.csv\"\r\n"
            f"Content-Type: text/csv\r\n\r\n").encode() + open(path, "rb").read() + f"\r\n--{b}--\r\n".encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    return json.load(urllib.request.urlopen(req, timeout=120))


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    api = sys.argv[1].rstrip("/")
    print("Health:", get(f"{api}/health"))
    for kind in ("legitimate", "suspicious"):
        r = post_json(f"{api}/v1/applications/score", get(f"{api}/v1/example/{kind}"))
        print(f"{kind:10s} -> {r['decision']:8s} score={r['score']:.4f}  top reason: {r['reasons'][0]['description']}")
    if len(sys.argv) > 2:
        print("Batch:", post_csv(f"{api}/v1/applications/batch?top=5", sys.argv[2])["summary"])


if __name__ == "__main__":
    main()
