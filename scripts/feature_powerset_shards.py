"""Execute one native partition, then require exact complete terminal coverage."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

import feature_powerset as proof

PARTITIONS = (1, 2, 3)
RECEIPT = "feature-powerset-receipt.json"
MAX_RECEIPT_BYTES = 4 * 1024 * 1024
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
PROGRESS = re.compile(
    r"(?:info: |::group::|##\[group\])running `([^`]+)` on ([\w-]+) \((\d+)/(\d+)\)"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value):
    return type(value) is int and value > 0


def sha(value, length):
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", value) is not None


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def decode(body):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "duplicate receipt field")
            result[key] = value
        return result

    require(0 < len(body) <= MAX_RECEIPT_BYTES, "invalid receipt size")
    value = json.loads(body, object_pairs_hook=unique)
    require(encode(value) == body, "noncanonical receipt")
    return value


def select_inventory():
    # Only the alias proof can fall back. A failing compile is never retried
    # or treated as permission to change the selected coverage.
    try:
        _, reduced = proof.prove()
    except (proof.ProofError, subprocess.CalledProcessError, OSError, ValueError) as error:
        print(f"Alias proof unavailable ({error}); partitioning complete native matrix", flush=True)
        return "original", proof.ORIGINAL, proof.output([*proof.ORIGINAL, "--print-command-list"]).splitlines()
    return "reduced", proof.REDUCED, reduced


def workspace_manifests():
    metadata = json.loads(proof.output(["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"]))
    members = set(metadata["workspace_members"])
    names = {}
    for package in metadata["packages"]:
        if package["id"] in members:
            manifest = str(Path(package["manifest_path"]).relative_to(Path.cwd()))
            require(manifest not in names, "duplicate workspace manifest")
            names[manifest] = package["name"]
    require(names and len(names) == len(members), "incomplete workspace manifest inventory")
    return names


def parse_inventory(raw, manifests):
    plan = []
    for line in raw:
        command = shlex.split(line)
        require(command[:3] == ["cargo", "check", "--locked"]
                and command.count("--manifest-path") == 1, f"unreviewed native command: {line}")
        index = command.index("--manifest-path") + 1
        require(index < len(command), "missing native manifest path")
        manifest = Path(command[index])
        if manifest.is_absolute():
            manifest = manifest.relative_to(Path.cwd())
        command[index] = manifest.as_posix()
        require(command[index] in manifests, f"unknown workspace manifest: {manifest}")
        plan.append((tuple(command), manifests[command[index]]))
    require(plan and len(plan) == len({command for command, _ in plan}), "empty or duplicate native inventory")
    return plan


def command_identity(commands):
    return {"count": len(commands), "sha256": hashlib.sha256(encode(commands)).hexdigest()}


def inventory_identity(plan):
    return command_identity([list(command) for command, _ in plan])


def progress_rows(lines, plan):
    rows = []
    for line in lines:
        match = PROGRESS.fullmatch(ANSI.sub("", line).strip())
        if not match:
            continue
        raw, package, index, total = match.groups()
        index, total = int(index), int(total)
        require(total == len(plan) and 1 <= index <= total
                and (not rows or rows[-1][0] < index), "invalid native progress order or count")
        command, expected_package = plan[index - 1]
        expected = list(command)
        manifest_index = expected.index("--manifest-path")
        del expected[manifest_index:manifest_index + 2]
        require(package == expected_package and shlex.split(raw) == expected,
                f"native command differs at index {index}")
        rows.append([index, list(command)])
    require(rows, "no physical native checks observed")
    return rows


def run_partition(command, partition, plan):
    # The full native print list is the authority: cargo-hack's partitioned
    # print path is not guaranteed to emit only that partition's real calls.
    # Record actual successful-child progress instead, preserving compiler logs.
    args = [*command, "--partition", f"{partition}/{len(PARTITIONS)}"]
    progress = []
    overflow = False
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as child:
        for line in child.stdout:
            print(line, end="", flush=True)
            if PROGRESS.fullmatch(ANSI.sub("", line).strip()):
                if len(progress) < len(plan):
                    progress.append(line)
                else:
                    overflow = True
        code = child.wait()
    if code:
        raise subprocess.CalledProcessError(code, args)
    require(not overflow, "unexpected extra native progress")
    return progress_rows(progress, plan)


def witness_commands():
    return [["cargo", "check", "--locked", "--manifest-path", str(manifest),
             "--no-default-features", "--features", aliases]
            for manifest, aliases, _ in proof.WITNESSES]


def current_scope():
    head = proof.output(["git", "rev-parse", "HEAD"]).strip()
    tree = proof.output(["git", "rev-parse", "HEAD^{tree}"]).strip()
    require(sha(head, 40) and sha(tree, 40) and head == os.environ.get("GITHUB_SHA")
            and not proof.output(["git", "status", "--porcelain", "--untracked-files=all"]),
            "unexpected source checkout")
    result = {"head": head, "tree": tree}
    for key, env in (("repo_id", "GITHUB_REPOSITORY_ID"), ("run", "GITHUB_RUN_ID"),
                     ("attempt", "GITHUB_RUN_ATTEMPT")):
        value = os.environ.get(env, "")
        require(re.fullmatch("[1-9][0-9]*", value) is not None, f"invalid {env}")
        result[key] = int(value)
    return result


def toolchain():
    executable = shutil.which("cargo-hack")
    require(executable is not None, "missing native cargo-hack")
    with Path(executable).open("rb") as stream:
        hack_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"rustc": proof.output(["rustc", "-vV"]).strip(),
            "cargo": proof.output(["cargo", "--version"]).strip(),
            "hack": proof.output(["cargo", "hack", "--version"]).strip(),
            "hack_sha256": hack_sha}


def receipt_name(scope, partition):
    return f"feature-powerset-{scope['run']}-attempt-{scope['attempt']}-{partition}"


def validate_receipt(receipt, scope, partition):
    require(isinstance(receipt, dict) and set(receipt) == {
        "scope", "partition", "mode", "toolchain", "inventory", "rows", "witnesses",
    }, "invalid receipt fields")
    received = receipt["scope"]
    require(isinstance(received, dict) and received == scope
            and all(type(received[key]) is type(value) for key, value in scope.items())
            and type(receipt["partition"]) is int and receipt["partition"] == partition,
            "wrong run, attempt, source or partition")
    mode = receipt["mode"]
    require(mode in ("reduced", "original"), "unknown coverage mode")
    tools = receipt["toolchain"]
    require(isinstance(tools, dict) and set(tools) == {"rustc", "cargo", "hack", "hack_sha256"}
            and all(isinstance(tools[key], str) and tools[key] for key in ("rustc", "cargo", "hack"))
            and sha(tools["hack_sha256"], 64), "invalid toolchain identity")
    identity = receipt["inventory"]
    require(isinstance(identity, dict) and set(identity) == {"count", "sha256"}
            and positive(identity["count"]) and sha(identity["sha256"], 64), "invalid inventory identity")
    rows = receipt["rows"]
    require(isinstance(rows, list) and rows, "empty partition receipt")
    last = 0
    for row in rows:
        require(isinstance(row, list) and len(row) == 2, "malformed actual command")
        index, command = row
        require(type(index) is int and last < index <= identity["count"]
                and isinstance(command, list) and command[:3] == ["cargo", "check", "--locked"]
                and all(isinstance(arg, str) and arg for arg in command), "invalid actual command")
        last = index
    expected = witness_commands() if mode == "reduced" and partition == 1 else []
    require(receipt["witnesses"] == expected, "invalid alias witness coverage")
    return receipt


def run_shard(partition, path):
    scope, tools = current_scope(), toolchain()
    mode, command, raw = select_inventory()
    plan = parse_inventory(raw, workspace_manifests())
    witnesses = witness_commands() if mode == "reduced" and partition == 1 else []
    for witness in witnesses:
        subprocess.run(witness, check=True)
    rows = run_partition(command, partition, plan)
    require(current_scope() == scope and toolchain() == tools, "source or toolchain changed during partition")
    receipt = {"scope": scope, "partition": partition, "mode": mode, "toolchain": tools,
               "inventory": inventory_identity(plan), "rows": rows, "witnesses": witnesses}
    validate_receipt(receipt, scope, partition)
    body = encode(receipt)
    decode(body)
    with path.open("xb") as output:
        output.write(body)
    print(f"Verified partition {partition}: {mode}, {len(rows)} native checks, "
          f"{len(witnesses)} alias witnesses, receipt SHA-256 {hashlib.sha256(body).hexdigest()}", flush=True)


def aggregate(receipts, scope, matrix_result):
    require(matrix_result == "success", "unsuccessful feature matrix")
    require(set(receipts) == set(PARTITIONS), "missing or extra partition receipts")
    values = [validate_receipt(decode(receipts[part]), scope, part) for part in PARTITIONS]
    first = values[0]
    require(all((value["mode"], value["toolchain"], value["inventory"]) ==
                (first["mode"], first["toolchain"], first["inventory"]) for value in values),
            "mixed native inventory, alias proof mode or toolchain")
    rows = [row for value in values for row in value["rows"]]
    count = first["inventory"]["count"]
    require(len(rows) == count and all(index == row[0] for index, row in enumerate(rows, 1)),
            "partition indices do not cover the exact ordered native inventory")
    commands = [row[1] for row in rows]
    require(len({tuple(command) for command in commands}) == count
            and command_identity(commands) == first["inventory"], "native command coverage differs")
    witnesses = sum(len(value["witnesses"]) for value in values)
    return {**first["inventory"], "mode": first["mode"], "witnesses": witnesses,
            "scope": scope, "receipt_sha256": {str(part): hashlib.sha256(receipts[part]).hexdigest()
                                               for part in PARTITIONS}}


def aggregate_directory(root, scope, matrix_result):
    require(root.is_dir() and not root.is_symlink(), "missing receipt directory")
    names = {receipt_name(scope, part): part for part in PARTITIONS}
    require({entry.name for entry in root.iterdir()} == set(names), "unexpected partition receipt directories")
    receipts = {}
    for name, part in names.items():
        directory = root / name
        path = directory / RECEIPT
        require(directory.is_dir() and not directory.is_symlink()
                and {entry.name for entry in directory.iterdir()} == {RECEIPT}
                and path.is_file() and not path.is_symlink()
                and path.stat().st_size <= MAX_RECEIPT_BYTES, "invalid partition receipt file")
        receipts[part] = path.read_bytes()
    return aggregate(receipts, scope, matrix_result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    shard = sub.add_parser("shard")
    shard.add_argument("partition", choices=PARTITIONS, type=int)
    shard.add_argument("receipt", type=Path)
    final = sub.add_parser("aggregate")
    final.add_argument("receipts", type=Path)
    args = parser.parse_args()
    if args.mode == "shard":
        run_shard(args.partition, args.receipt)
    else:
        result = aggregate_directory(args.receipts, current_scope(), os.environ.get("MATRIX_RESULT"))
        print("POWERSET_AGGREGATE " + encode(result).decode().strip())


if __name__ == "__main__":
    main()
