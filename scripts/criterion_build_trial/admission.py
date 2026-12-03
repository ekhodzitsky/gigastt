"""Admit official Cargo source packages for one isolated Criterion role."""
from ast import literal_eval, parse
from hashlib import file_digest, sha256
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tomllib

HERE = Path(__file__).resolve().parent
REFERENCE_SHA = "c87b492e078175f35f0b41fe5d864514a07f7ff167e2ba484b48a1d502cf440a"
CONFIG = {"dl": "https://static.crates.io/crates", "api": "https://crates.io"}
PLAN = {
    "bench": ["bench", "-p", "gigastt-core", "--features", "__internals", "--no-run"],
    "overlay": ["build", "--profile", "bench", "-p", "gigastt-core",
                "--features", "__internals", "--example", "tokenizer_crossover"],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as data:
        return file_digest(data, "sha256").hexdigest()


def regular(path):
    return path.is_file() and path.resolve(strict=True) == path


def reference_and_lock(workspace):
    reference_file = HERE / "reference.json"
    require(sha(reference_file) == REFERENCE_SHA, "unapproved reference")
    ref = json.loads(reference_file.read_text())
    archives = ref["archive_sha256"]
    ref["archive_sha256"] = {f"{name}-{version}.crate": checksum for name, version, checksum in archives}
    require(len(archives) == len(ref["archive_sha256"]) == 315, "duplicate or missing archive reference")
    lock = workspace / "Cargo.lock"
    require(regular(lock) and sha(lock) == ref["reference_lock_sha256"], "unapproved Cargo.lock")
    parsed = tomllib.loads(lock.read_text())
    require(parsed["version"] == 4, "unsupported lock version")
    lock_files, sparse_versions = {}, {}
    for p in parsed["package"]:
        if "source" not in p:
            continue
        require(p["source"] == ref["registry"], "wrong registry in lock")
        file = f"{p['name']}-{p['version']}.crate"
        require(file not in lock_files, "duplicate lock archive name")
        lock_files[file] = p["checksum"]
        sparse_versions.setdefault(p["name"], {})[p["version"]] = p["checksum"]
    require(len(ref["archive_sha256"]) == 315
            and ref["archive_sha256"].items() <= lock_files.items(), "wrong selected registry closure")
    return ref, lock_files, sparse_versions


def index_path(name):
    prefix = {1: "1", 2: "2", 3: f"3/{name[0]}"}.get(len(name), f"{name[:2]}/{name[2:4]}")
    return Path(".cache") / prefix / name


def check_sparse(path, pins):
    require(regular(path), "non-regular sparse metadata path")
    data = path.read_bytes()
    require(data[:5] == b"\x03\x02\0\0\0", "unexpected sparse metadata format")
    tag, *pairs, end = data[5:].split(b"\0")
    require(tag.startswith((b'etag: ', b'last-modified: ')) and not end, "unexpected sparse response validator")
    seen = set()
    for version, row in zip(pairs[::2], pairs[1::2], strict=True):
        version = version.decode()
        if version in pins:
            record = json.loads(row)
            require(version not in seen and record["name"] == path.name
                    and record["vers"] == version and record["cksum"] == pins[version],
                    "sparse metadata checksum mismatch")
            seen.add(version)
    return seen


def admitted(home_base, destination, ref, lock_files, sparse_versions):
    require(home_base.is_dir() and home_base == home_base.resolve(strict=True), "noncanonical input CARGO_HOME")
    require(not destination.exists() and not destination.is_symlink() and destination == destination.resolve(),
            "destination CARGO_HOME already exists or is noncanonical")
    require(not any((home_base / n).exists() or (home_base / n).is_symlink()
                    for n in ("config", "config.toml", "credentials", "credentials.toml", "git", "bin", "target")),
            "acquisition home contains non-registry Cargo state")
    registry = home_base / "registry"
    handle = ref["sparse_cache_dir"]
    require({p.name for p in (registry / "cache").iterdir()} == {handle}
            and {p.name for p in (registry / "index").iterdir()} == {handle}, "wrong acquisition registry directory")
    archived, sparse = registry / "cache" / handle, registry / "index" / handle
    config = sparse / "config.json"
    require(regular(config) and json.loads(config.read_text()) == CONFIG, "wrong registry configuration")
    acquired = {}
    for package in sorted(archived.iterdir()):
        require(regular(package) and package.name in lock_files, "foreign or non-regular crate archive")
        checksum = sha(package)
        require(checksum == lock_files[package.name], f"archive checksum mismatch: {package.name}")
        acquired[package.name] = checksum
    keep = ref["archive_sha256"]
    require(keep.items() <= acquired.items(), "missing required crate archive")
    represented = set()
    metadata = {}
    for name, pins in sparse_versions.items():
        path = sparse / index_path(name)
        if path.exists() or path.is_symlink():
            represented.update(f"{name}-{version}.crate" for version in check_sparse(path, pins))
            metadata[index_path(name)] = path
    require(keep.keys() <= represented, "missing required sparse metadata")
    to_copy = {Path("registry/cache") / handle / name: archived / name for name in keep}
    to_copy.update({Path("registry/index") / handle / p: src for p, src in metadata.items()})
    to_copy[Path("registry/index") / handle / "config.json"] = config
    destination.mkdir()
    for relative, src in to_copy.items():
        dst = destination / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        expected = keep[src.name] if src.name in keep else sha(src)
        shutil.copyfile(src, dst)
        require(sha(dst) == expected, "source changed while staging")
    return dict(acquired=len(acquired), admitted=len(keep), sparse_names=len(metadata))


def checked_subprocess(args, cwd, env):
    return subprocess.run(args, cwd=cwd, env=env, check=True, capture_output=True, timeout=45).stdout


def verify_units(workspace, role_home, tool_bin, outputs, ref):
    require("CARGO_NET_OFFLINE" not in os.environ, "CARGO_NET_OFFLINE must stay absent")
    require(not any((p / ".cargo" / file).exists() or (p / ".cargo" / file).is_symlink()
                    for p in (workspace, *workspace.parents) for file in ("config", "config.toml")),
            "unexpected ancestor Cargo configuration")
    outputs.mkdir(exist_ok=False)
    target = outputs / "target"
    env = {"HOME": str(role_home), "PATH": f"{tool_bin}:/usr/bin:/bin", "LANG": "C",
           "CARGO_HOME": str(role_home), "CARGO_TARGET_DIR": str(target),
           "CARGO_REGISTRIES_CRATES_IO_PROTOCOL": "sparse", "CARGO_INCREMENTAL": "0",
           "RUSTC": str(HERE / "no-codegen.py"), "FROZEN_RUSTC": str(tool_bin / "rustc"),
           "RUSTC_INVOCATIONS": str(outputs / "rustc-args.jsonl")}
    cargo = tool_bin / "cargo"
    cargo_version = checked_subprocess([cargo, "-V"], workspace, env).decode().strip()
    require(cargo_version == ref["cargo_version"], "wrong Cargo version")
    rustc_version = checked_subprocess([tool_bin/"rustc", "-vV"], workspace, env).decode()
    require("commit-hash: " + ref["rustc_commit"] + "\n" in rustc_version, "wrong Rust compiler")

    def plan(mode):
        command = [cargo, *PLAN[mode], "--frozen", "--unit-graph", "-Z", "unstable-options"]
        raw = checked_subprocess(command, workspace, {**env, "RUSTC_BOOTSTRAP": "1"})
        (outputs / f"{mode}.json").write_bytes(raw)
        normalized = raw.decode().replace(str(workspace), "<source>").replace(str(role_home), "<home>")
        digest = sha256(json.dumps(json.loads(normalized), sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        require(digest == ref["graph_sha256"][mode], f"compiled-unit graph changed: {mode}")
        return digest

    result = {"bench": plan("bench")}
    manifest = workspace / "crates/gigastt-core/Cargo.toml"
    example = manifest.parent / "examples/tokenizer_crossover.rs"
    wrapper = workspace / "scripts/tokenizer_measurement/tokenizer_wrapper.rs"
    require(all(regular(p) for p in (manifest, wrapper)) and not example.exists() and not example.is_symlink()
            and example.parent.resolve() == example.parent
            and sha(wrapper) == ref["tokenizer_wrapper_sha256"], "unsafe tokenizer overlay input")
    src = (workspace / "scripts/tokenizer_comparison.py").read_text()
    overlay, = [literal_eval(node.value) for node in parse(src).body
                if getattr(node, "targets", None) and getattr(node.targets[0], "id", "") == "OVERLAY"]
    initial = manifest.read_bytes()
    with example.open("xb") as stream:
        try:
            stream.write(wrapper.read_bytes())
            stream.flush()
            manifest.write_bytes(initial + overlay)
            result["overlay"] = plan("overlay")
        finally:
            example.unlink()
            manifest.write_bytes(initial)
    require(not target.exists(), "planner generated a Cargo target")
    require(sha(workspace/"Cargo.lock") == ref["reference_lock_sha256"], "lock changed during planner")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("workspace", "acquisition-home", "role-home", "tool-bin", "outputs"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    require(args.workspace.is_absolute() and args.workspace.resolve() == args.workspace
            and not (args.workspace / ".git").exists() and not (args.workspace / ".git").is_symlink(),
            "workspace must be an isolated canonical source archive")
    require("CARGO_NET_OFFLINE" not in os.environ, "CARGO_NET_OFFLINE must stay absent")
    ref, lock_files, sparse_versions = reference_and_lock(args.workspace)
    result = admitted(args.acquisition_home, args.role_home, ref, lock_files, sparse_versions)
    result["unit_graph_sha256"] = verify_units(args.workspace, args.role_home, args.tool_bin, args.outputs, ref)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.stderr.decode()) from error
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
