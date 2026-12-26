"""Build the tabkit-tfm metapackage from a single tfmkit wheel."""

import subprocess
import sys
from email import message_from_bytes
from email.policy import default
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import tomli_w


def build_alias(wheel: Path, output: Path) -> None:
    with ZipFile(wheel) as archive:
        (metadata,) = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        package = message_from_bytes(archive.read(metadata), policy=default)
    if package["Name"] != "tfmkit":
        raise ValueError(f"Expected a tfmkit wheel, got {package['Name']}")

    version = package["Version"]
    extras = package.get_all("Provides-Extra", [])
    project = {
        "name": "tabkit-tfm",
        "version": version,
        "description": package["Summary"],
        "keywords": package["Keywords"].split(","),
        "requires-python": package["Requires-Python"],
        "license": "Apache-2.0",
        "readme": "README.md",
        "dependencies": [f"tfmkit=={version}"],
        "optional-dependencies": {extra: [f"tfmkit[{extra}]=={version}"] for extra in extras},
        "urls": dict(url.split(", ", 1) for url in package.get_all("Project-URL")),
    }
    config = {
        "build-system": {"requires": ["setuptools>=80"], "build-backend": "setuptools.build_meta"},
        "project": project,
        "tool": {"setuptools": {"packages": []}},
    }
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "pyproject.toml").write_text(tomli_w.dumps(config), encoding="utf-8")
        (root / "README.md").write_text(
            "# TabKit\n\n"
            "TabKit is a unified PyTorch framework for tabular foundation models. "
            "This metapackage installs the same version of [tfmkit](https://pypi.org/project/tfmkit/) "
            "with the same optional extras. All Python code comes from `tfmkit`.\n\n"
            "```bash\npython -m pip install 'tabkit-tfm[kumo,lattice]'\n```\n\n"
            "```python\nimport tabkit as tk\nprint(tk.list_models())\n```\n",
            encoding="utf-8",
        )
        subprocess.run([sys.executable, "-m", "build", "--outdir", str(output.resolve()), directory], check=True)


if __name__ == "__main__":
    _, wheel, output = sys.argv
    build_alias(Path(wheel), Path(output))
