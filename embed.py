"""Turn the texts in texts.json into embeddings and save them in embeddings.json.

You only need to run this if you change texts.json. The saved file is part of
the project, so the demo runs without a key.

Run:  python3 embed.py
"""
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

MODEL = "amazon.titan-embed-text-v2:0"
DIMENSIONS = 256      # the model can give 256, 512 or 1024 numbers per text
MAX_CALLS = 40        # hard limit: one call per text, never more than this
KEY_FILE = Path.home() / ".config" / "ai-demos" / "bedrock.env"
HERE = Path(__file__).parent


def load_key_file() -> None:
    if not KEY_FILE.exists():
        return
    for line in KEY_FILE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))


def embed(text: str) -> list[float]:
    """One call: one text in, a list of numbers out."""
    region = os.environ["AWS_REGION"]
    url = (f"https://bedrock-runtime.{region}.amazonaws.com/model/"
           f"{urllib.parse.quote(MODEL, safe='')}/invoke")
    body = {"inputText": text, "dimensions": DIMENSIONS, "normalize": True}
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['AWS_BEARER_TOKEN_BEDROCK']}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)["embedding"]
    except urllib.error.HTTPError as error:
        sys.exit(f"Bedrock said no ({error.code}): {error.read().decode()[:300]}")


def main() -> None:
    load_key_file()
    for name in ("AWS_BEARER_TOKEN_BEDROCK", "AWS_REGION"):
        if not os.environ.get(name):
            sys.exit(f"Missing {name}. Put it in {KEY_FILE}")

    data = json.loads((HERE / "texts.json").read_text())
    everything = data["texts"] + data["questions"]
    if len(everything) > MAX_CALLS:
        sys.exit(f"{len(everything)} texts need more than {MAX_CALLS} calls. Stopped.")

    vectors = []
    for number, text in enumerate(everything, 1):
        vectors.append([round(x, 6) for x in embed(text)])
        print(f"  {number}/{len(everything)} done", end="\r")

    count = len(data["texts"])
    out = {
        "model": MODEL,
        "dimensions": DIMENSIONS,
        "texts": [{"text": t, "embedding": v} for t, v in zip(data["texts"], vectors[:count])],
        "questions": [{"text": t, "embedding": v} for t, v in zip(data["questions"], vectors[count:])],
    }
    (HERE / "embeddings.json").write_text(json.dumps(out))
    print(f"\nSaved {len(everything)} embeddings of {DIMENSIONS} numbers each.")


if __name__ == "__main__":
    main()
