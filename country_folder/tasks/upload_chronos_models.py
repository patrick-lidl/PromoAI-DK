"""Download Chronos models from HuggingFace and upload to Azure Blob Storage."""

import argparse
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download
from infrastructure_api import AzureBlobManager

AVAILABLE_MODELS = [
    "amazon/chronos-2",
    "autogluon/chronos-2-synth",
    "autogluon/chronos-2-small",
]


def main(models: list[str]) -> int:
    """Download Chronos models from HuggingFace and upload to Azure Blob Storage.

    Args:
        models: List of model names to download and upload.
    """
    blob_manager = AzureBlobManager(supported_file_extensions=None)

    for model_name in models:
        if model_name not in AVAILABLE_MODELS:
            print(f"Warning: {model_name} not in known models: {AVAILABLE_MODELS}")

        print(f"Downloading {model_name} from HuggingFace...")

        with tempfile.TemporaryDirectory() as temp_dir:
            local_path = snapshot_download(
                repo_id=model_name,
                local_dir=Path(temp_dir) / model_name.replace("/", "_"),
            )

            model_folder = model_name.replace("/", "_")
            blob_prefix = f"models/{model_folder}"

            print(f"Uploading {model_name} to blob storage at {blob_prefix}...")

            for file_path in Path(local_path).rglob("*"):
                if file_path.is_file():
                    relative_path = file_path.relative_to(local_path)
                    blob_path = f"{blob_prefix}/{relative_path}"
                    blob_manager.upload_blob(str(file_path), blob_path, overwrite=True)

            print(f"Uploaded {model_name} to {blob_prefix}")

    print("All models uploaded successfully")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download Chronos models from HuggingFace and upload to Azure Blob Storage"
    )
    parser.add_argument(
        "models",
        nargs="+",
        choices=AVAILABLE_MODELS,
        help=f"Chronos models to download and upload. Available: {AVAILABLE_MODELS}",
    )
    return parser


if __name__ == "__main__":
    parser = _build_parser()
    args = parser.parse_args()

    raise SystemExit(main(args.models))
