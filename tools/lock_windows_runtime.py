"""Regenerate Windows CPython 3.12 locks from explicit pins, never latest versions.

Run with Python 3.12 and packaging installed:
    python tools/lock_windows_runtime.py
Only public PyPI release and hash-checked wheel metadata are read. Nothing installs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
from email.parser import BytesParser
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

ROOT = Path(__file__).resolve().parent.parent
TAGS = list(cpython_tags((3, 12), abis=["cp312"], platforms=["win_amd64"]))
TAGS += list(compatible_tags((3, 12), interpreter="cp312", platforms=["win_amd64"]))
RANK = {tag: rank for rank, tag in reversed(list(enumerate(TAGS)))}
ENVIRONMENT = {**default_environment(), "implementation_name": "cpython",
               "implementation_version": "3.12.0", "os_name": "nt",
               "platform_machine": "AMD64", "platform_python_implementation": "CPython",
               "platform_release": "10", "platform_system": "Windows",
               "platform_version": "10", "python_full_version": "3.12.0",
               "python_version": "3.12", "sys_platform": "win32"}


def fetch(url: str) -> bytes:
    with urlopen(url, timeout=45) as response:
        return response.read()


def wheel_metadata(item: tuple[str, str]):
    name, version = item
    release = json.loads(fetch(f"https://pypi.org/pypi/{name}/{version}/json"))
    candidates = []
    for file in release["urls"]:
        if file["packagetype"] != "bdist_wheel" or file["yanked"]:
            continue
        wheel_name, wheel_version, _, tags = parse_wheel_filename(file["filename"])
        ranks = [RANK[tag] for tag in tags if tag in RANK]
        if (wheel_name != name or wheel_version != Version(version) or not ranks
                or not SpecifierSet(file.get("requires_python") or "").contains("3.12.0")):
            continue
        candidates.append((min(ranks), file["filename"], file))
    if not candidates:
        raise ValueError(f"no_windows_cp312_wheel:{name}=={version}")
    file = min(candidates, key=lambda candidate: candidate[:2])[2]
    if not file["url"].startswith("https://files.pythonhosted.org/"):
        raise ValueError("non_public_wheel_url")
    metadata_hash = file.get("core-metadata") or file.get("dist_info_metadata")
    if isinstance(metadata_hash, dict) and metadata_hash.get("sha256"):
        content = fetch(file["url"] + ".metadata")
        if hashlib.sha256(content).hexdigest() != metadata_hash["sha256"]:
            raise ValueError(f"wheel_metadata_hash_mismatch:{name}")
    else:
        wheel = fetch(file["url"])
        if hashlib.sha256(wheel).hexdigest() != file["digests"]["sha256"]:
            raise ValueError(f"wheel_hash_mismatch:{name}")
        with ZipFile(io.BytesIO(wheel)) as archive:
            names = [entry for entry in archive.namelist() if entry.endswith(".dist-info/METADATA")]
            if len(names) != 1:
                raise ValueError(f"invalid_wheel_metadata:{name}")
            content = archive.read(names[0])
    metadata = BytesParser().parsebytes(content)
    if (canonicalize_name(metadata["Name"]) != name or metadata["Version"] != version
            or not SpecifierSet(metadata.get("Requires-Python", "")).contains("3.12.0")):
        raise ValueError(f"wheel_identity_mismatch:{name}")
    requirements = [Requirement(value) for value in metadata.get_all("Requires-Dist", [])]
    provided_extras = {canonicalize_name(extra) for extra in metadata.get_all("Provides-Extra", [])}
    return name, (file["filename"], file["digests"]["sha256"], requirements, provided_extras)


def generate(inputs: Path, destination: Path) -> None:
    config = json.loads(inputs.read_text(encoding="utf-8"))
    if config["version"] != 1 or set(config["profiles"]) != {"cpu", "nvidia"}:
        raise ValueError("unsupported_profile_inputs")
    profiles = {}
    versions = {}
    for profile, specific in config["profiles"].items():
        pins = {}
        for text, version in {**config["common"], **specific}.items():
            requirement = Requirement(f"{text}=={version}")
            name = canonicalize_name(requirement.name)
            if name in pins or name in versions and versions[name] != version:
                raise ValueError(f"conflicting_pin:{name}")
            pins[name] = (text, version, {canonicalize_name(extra) for extra in requirement.extras})
            versions[name] = version
        profiles[profile] = pins
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        metadata = dict(executor.map(wheel_metadata, sorted(versions.items())))
    outputs = {}
    for profile, pins in profiles.items():
        extras = {name: set(pin[2]) for name, pin in pins.items()}
        changed = True
        while changed:
            changed = False
            for name, (_, version, _) in pins.items():
                unsupported = extras[name] - metadata[name][3]
                if unsupported:
                    raise ValueError(f"unsupported_extra:{name}:{','.join(sorted(unsupported))}")
                for dependency in metadata[name][2]:
                    if dependency.marker and not any(dependency.marker.evaluate({**ENVIRONMENT, "extra": extra})
                                                    for extra in extras[name] | {""}):
                        continue
                    dependency_name = canonicalize_name(dependency.name)
                    if (dependency.url or dependency_name not in pins
                            or not dependency.specifier.contains(pins[dependency_name][1], prereleases=True)):
                        raise ValueError(f"unresolved_dependency:{name}:{dependency}")
                    missing = {canonicalize_name(extra) for extra in dependency.extras} - extras[dependency_name]
                    if missing:
                        extras[dependency_name].update(missing)
                        changed = True
        lines = ["# Generated by tools/lock_windows_runtime.py from requirements/windows-profiles.json.",
                 "# Windows x64; CPython 3.12; public PyPI wheels only."]
        if profile == "nvidia":
            lines += ["# CUDA/cuDNN pins follow the selected ORT wheel's cuda,cudnn extras.",
                      "# NVIDIA driver and Microsoft VC++ runtime are external prerequisites.",
                      "# model/provider validation is required before activation."]
        for name, (_, version, _) in sorted(pins.items()):
            resolved_extras = extras[name]
            text = name + ("[" + ",".join(sorted(resolved_extras)) + "]" if resolved_extras else "")
            filename, digest, _, _ = metadata[name]
            lines += [f"# {filename}", f"{text}=={version} --hash=sha256:{digest}"]
        outputs[profile] = "\n".join(lines) + "\n"
    destination.mkdir(parents=True, exist_ok=True)
    for profile, content in outputs.items():
        (destination / f"windows-{profile}.lock").write_text(content, encoding="utf-8", newline="\n")
        print(f"{profile}: {len(profiles[profile])} pinned Windows wheels")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "requirements" / "windows-profiles.json")
    parser.add_argument("--output", type=Path, default=ROOT / "requirements")
    args = parser.parse_args()
    generate(args.inputs, args.output)


if __name__ == "__main__":
    main()
