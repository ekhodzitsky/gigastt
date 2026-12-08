"""Run Cargo Hack's full semantic feature coverage, deduplicating reviewed aliases.

The complete native inventory remains the authority. If the deliberately narrow
proof cannot establish equivalence, run the original matrix instead. Compiler
failures are never caught by the proof fallback.
"""
import hashlib
import json
import re
import shlex
import subprocess
from pathlib import Path

ALIASES = frozenset({"unlace", "extended-aac"})
CORE = Path("crates/gigastt-core/Cargo.toml")
SERVER = Path("crates/gigastt/Cargo.toml")
ORIGINAL = ["cargo", "hack", "check", "--feature-powerset", "--workspace",
            "--exclude-features", "coreml,cuda,nnapi,ane", "--locked"]
REDUCED = [*ORIGINAL[:-2], ORIGINAL[-2] + ",unlace,extended-aac", ORIGINAL[-1]]
# Build scripts can observe feature environment variables indirectly. Their
# reviewed source is small; any edit requires renewed review or full coverage.
BUILD_SCRIPTS = {
    "crates/gigastt-core/build.rs": "4925bf4955517cd062440722727996f5edf3391061b55d5ae97c58b59c5e5a70",
    "crates/gigastt-ffi/build.rs": "64810a353441b7a0e5b9d3ab23442658d2ebd0d612db2b190c609ea858fdec8c",
    "crates/gigastt-node/build.rs": "d49689c36359fe31c52a3f5bfcc84ce95fbf7d69d5d8180f3a8d5b80dede7839",
    "crates/gigastt-quantize/build.rs": "830c757f297e371c2eb575c9fb4462815be2c83f106e37b18ee6a28d787226c9",
}
# Explicitly cover old entry points independently from canonical closure coverage.
WITNESSES = [
    (CORE, "unlace", "file-decode"),
    (CORE, "extended-aac", "file-decode"),
    (CORE, "unlace,extended-aac,legacy-webm-opus", "legacy-webm-opus"),
    (SERVER, "unlace,extended-aac", ""),
    (SERVER, "unlace,extended-aac,legacy-webm-opus", "legacy-webm-opus"),
]


class ProofError(Exception):
    """The limited alias proof cannot be applied."""


def require(condition, message):
    if not condition:
        raise ProofError(message)


def output(command):
    return subprocess.check_output(command, text=True)


def check_source(path, source):
    # A quoted alias can observe cfg/check-cfg; also reject raw strings and
    # feature-variable enumeration. Module paths such as unlace::Reader are
    # unrelated to Cargo feature aliases.
    if path in BUILD_SCRIPTS:
        require(hashlib.sha256(source).hexdigest() == BUILD_SCRIPTS[path],
                f"reviewed build script changed: {path}")
        return
    if path == "crates/gigastt-quantize/src/onnx_proto.rs":
        source = source.replace(b'include!(concat!(env!("OUT_DIR"), "/onnx.rs"));', b"")
    require(not re.search(rb"\binclude\s*!", source),
            f"unreviewed generated source: {path}")
    # Ordinary literal .rs modules are covered by the tracked source scan;
    # reject other suffixes and computed path expressions.
    source_without_paths = re.sub(rb'path\s*=\s*"[^"\\]+\.rs"', b"", source)
    require(not re.search(rb"\#\s*\[\s*(?:cfg_attr[^\]]*?)?\bpath\s*=", source_without_paths),
            f"unreviewed source path: {path}")
    require(not re.search(rb'["\'](?:unlace|extended[-_]aac)["\']|CARGO_(?:CFG_)?FEATURE|\bvars(?:_os)?\b|feature\s*=\s*"[^"\n]*\\',
                          source, re.I),
            f"potential feature-label observer: {path}")


def closure(features, selected, is_core=False):
    """Cargo local-feature fixed point, preserving dependency activation edges."""
    seen = set()
    pending = list(selected)
    while pending:
        feature = pending.pop()
        if feature in seen:
            continue
        seen.add(feature)
        pending.extend(features.get(feature, []))
    seen.difference_update(ALIASES)
    if not is_core:
        # For the server a mandatory dependency already enables file-decode;
        # these two forwarding edges activate only the inert core labels.
        seen.difference_update(f"gigastt-core/{alias}" for alias in ALIASES)
    return frozenset(seen)


def parse_command(line, manifests):
    parts = shlex.split(line)
    require(len(parts) in (5, 6, 8) and parts[:4] == ["cargo", "check", "--locked", "--manifest-path"]
            and (len(parts) == 5 or parts[5] == "--no-default-features"), f"unreviewed native command: {line}")
    manifest = Path(parts[4])
    require(manifest in manifests, f"unknown manifest: {manifest}")
    if len(parts) == 8:
        require(parts[6] == "--features", f"unreviewed flags: {line}")
        selectors = parts[7].split(",")
        features = set(selectors)
        require(len(features) == len(selectors) and all(features), f"empty feature: {line}")
    else:
        features = {"default"} if len(parts) == 5 and "default" in manifests[manifest] else set()
    return manifest, features


def compare_coverage(full, reduced):
    require(full == reduced, "native normalized feature inventories differ")


def inspect_workspace():
    metadata = json.loads(output(["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"]))
    workspace = set(metadata["workspace_members"])
    features = {}
    build_scripts = set()
    sources = set(output(["git", "ls-files", "--", "*.rs"]).splitlines())
    for package in metadata["packages"]:
        if package["id"] not in workspace:
            continue
        manifest = Path(package["manifest_path"]).relative_to(Path.cwd())
        graph = package["features"]
        features[manifest] = graph
        expected = {alias: ["file-decode"] if manifest == CORE else [f"gigastt-core/{alias}"]
                    for alias in ALIASES} if manifest in (CORE, SERVER) else {}
        require({key: value for key, value in graph.items() if key in ALIASES} == expected,
                f"alias definitions changed: {manifest}")
        for key, edges in graph.items():
            for edge in edges:
                if edge in ALIASES or any(edge.endswith("/" + alias) for alias in ALIASES):
                    require(key in expected and edge in expected[key], f"unexpected alias edge: {manifest}: {key}")
        for dep in package["dependencies"]:
            require(not ALIASES.intersection(dep["features"]), f"unexpected dependency feature: {manifest}")
        for target in package["targets"]:
            require(str(Path(target["src_path"]).relative_to(Path.cwd())) in sources,
                    f"unreviewed target source: {target['src_path']}")
            require(not ALIASES.intersection(target.get("required-features", [])),
                    f"alias required by target: {manifest}")
            if "custom-build" in target["kind"]:
                build_scripts.add(str(Path(target["src_path"]).relative_to(Path.cwd())))
        if manifest == SERVER:
            require(any(dep["name"] == "gigastt-core" and dep["kind"] is None
                        and dep["target"] is None and not dep["optional"]
                        and dep["rename"] is None and dep.get("path") == str(Path.cwd() / CORE.parent)
                        and "file-decode" in dep["features"] for dep in package["dependencies"]),
                    "server no longer unconditionally enables core file-decode")
        raw = manifest.read_text()
        require(not re.search(r'cfg[^\]]*feature[^\]]*(?:extended-aac|unlace)', raw),
                f"alias in target condition: {manifest}")
    require(CORE in features and SERVER in features, "expected workspace packages missing")
    require(build_scripts == set(BUILD_SCRIPTS), "workspace build script inventory changed")
    for path in sorted(sources):
        check_source(path, Path(path).read_bytes())
    return features


def inventory(command, features):
    raw = output([*command, "--print-command-list"]).splitlines()
    require(raw and len(raw) == len(set(raw)), "empty or duplicate native command inventory")
    keys = set()
    for line in raw:
        manifest, selected = parse_command(line, features)
        require(selected <= features[manifest].keys(), f"unknown feature in native command: {line}")
        keys.add((manifest, closure(features[manifest], selected, manifest == CORE)))
    return raw, keys


def tree(manifest, selected):
    command = ["cargo", "tree", "--locked", "--manifest-path", str(manifest),
               "--no-default-features", "--color", "never", "--prefix", "depth", "--format", "{p}|{f}"]
    if selected:
        command.extend(["--features", selected])
    rows = []
    for line in output(command).splitlines():
        package, separator, feature_list = line.partition("|")
        require(separator, f"unreviewed Cargo tree row: {line}")
        labels = [label for label in feature_list.removesuffix(" (*)").split(",") if label]
        if any(package.endswith(f" ({Path.cwd() / manifest.parent})") for manifest in (CORE, SERVER)):
            labels = [label for label in labels if label not in ALIASES]
        rows.append((package, tuple(sorted(labels)), feature_list.endswith(" (*)")))
    return rows


def prove():
    print(output(["cargo", "hack", "--version"]).strip(), flush=True)
    features = inspect_workspace()
    full, full_keys = inventory(ORIGINAL, features)
    reduced, reduced_keys = inventory(REDUCED, features)
    compare_coverage(full_keys, reduced_keys)
    require(len(reduced) == len(reduced_keys), "duplicate reduced effective class")
    for name, raw in (("original", full), ("reduced", reduced)):
        print(f"{name} inventory SHA-256: {hashlib.sha256(chr(10).join(raw).encode()).hexdigest()}", flush=True)
    for manifest, aliases, canonical in WITNESSES:
        require(tree(manifest, aliases) == tree(manifest, canonical),
                f"resolved dependency graph differs: {manifest} {aliases}")
    print(f"Verified native coverage: {len(full)} original commands -> "
          f"{len(reduced)} reduced commands; {len(full_keys)} effective classes", flush=True)
    return full, reduced


def main():
    try:
        prove()
    except (ProofError, subprocess.CalledProcessError, OSError, ValueError) as error:
        print(f"Alias proof unavailable ({error}); executing complete native matrix", flush=True)
        subprocess.run(ORIGINAL, check=True)
        return
    for manifest, aliases, _ in WITNESSES:
        subprocess.run(["cargo", "check", "--locked", "--manifest-path", str(manifest),
                        "--no-default-features", "--features", aliases], check=True)
    subprocess.run(REDUCED, check=True)


if __name__ == "__main__":
    main()
