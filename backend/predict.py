"""Run inference on one image from the command line."""

import argparse
import json

from PIL import Image

from backend.app.inference import predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    args = parser.parse_args()
    with Image.open(args.image) as image:
        result = predict(image)
    result.pop("heatmap_data_url", None)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
