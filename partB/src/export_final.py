"""Create a local handoff archive and a checksum manifest for Part C."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile


def export_final(config_path, results_dir, archive_path):
    config = json.loads(config_path.read_text())
    model_names = [
        f"models/{scenario}_{name}.joblib"
        for scenario, models in config["models"].items()
        for name in models
    ]
    files = {"final_config.json": config_path}
    files.update({name: results_dir / name for name in
                  ["results.csv", "run.json", "predictions.npz", *model_names]})
    manifest = {"files": {}}
    for name, path in files.items():
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest["files"][name] = {"bytes": path.stat().st_size, "sha256": checksum}

    content = json.dumps(manifest, indent=2) + "\n"
    with ZipFile(archive_path, mode="x", compression=ZIP_STORED) as archive:
        for name, path in files.items():
            archive.write(path, name)
        archive.writestr("manifest.json", content)
    (results_dir / "manifest.json").write_text(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "results", "archive"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    export_final(args.config, args.results, args.archive)
