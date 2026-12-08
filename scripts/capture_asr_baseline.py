"""Optional, capture-only evidence from an already successful physical ASR job."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import tempfile

import performance_identity as identity

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("asr", Path(__file__).with_name("asr-performance.py"))
ASR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ASR)
REPOSITORY = "ekhodzitsky/gigastt"
HOST_ROOT = Path("/home/runner/work/gigastt/gigastt")
HOST_TEMP = Path("/home/runner/work/_temp")
MAX_ELF = 128 * 1024 * 1024
MAX_REPORT = 16 * 1024 * 1024
MAX_BUILD_LOG = 16 * 1024 * 1024
LOADER = "/lib64/ld-linux-x86-64.so.2"
# Authenticated Ubuntu 26.04 hosted loader with the trace-program main ELF row.
# glibc elf/rtld.c prints main_map first in that mode; this is the already
# attested executable, not a named dependency. Unknown loader identities do
# not get the alternate syntax.
MAIN_TRACE_LOADER_SHA256 = "1fe5c066cc2b552c8bf2a50f1a53d8e7054c19beadea4442dbd5128190b126f0"
SONAME = r"[A-Za-z0-9_.+-]{1,128}\.so(?:\.[A-Za-z0-9_.+-]+)*"


class Unavailable(Exception):
    """No capture; the original physical gate is unaffected."""


def require(condition, reason):
    if not condition:
        raise Unavailable(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def regular(path, limit):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1
            and path.resolve(strict=True) == path and 0 < info.st_size <= limit,
            "unexpected capture input type or size")
    return info


def bounded_bytes(path, limit):
    before = regular(path, limit)
    data = path.read_bytes()
    after = regular(path, limit)
    require(len(data) == before.st_size and
            (before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_ino, after.st_size, after.st_mtime_ns), "capture input mutated")
    return data


def hosted_context(env):
    require(env.get("GITHUB_ACTIONS") == "true" and env.get("RUNNER_OS") == "Linux"
            and env.get("RUNNER_ARCH") == "X64" and env.get("GITHUB_REPOSITORY") == REPOSITORY
            and env.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
            and env.get("ASR_CAPTURE_REQUESTED") == "true" and env.get("ASR_COMPARE_OUTCOME") == "success",
            "capture is not an opted-in hosted physical comparison")
    head = env["GITHUB_SHA"]
    require(re.fullmatch("[0-9a-f]{40}", head) and env.get("GITHUB_WORKFLOW_SHA") == head
            and env.get("GITHUB_WORKFLOW_REF", "").startswith(REPOSITORY + "/" + identity.WORKFLOW + "@"),
            "unexpected hosted workflow identity")
    require(ROOT == HOST_ROOT and Path(env["GITHUB_WORKSPACE"]).resolve(strict=True) == ROOT
            and Path(env["RUNNER_TEMP"]).resolve(strict=True) == HOST_TEMP
            and Path(tempfile.gettempdir()).resolve(strict=True) in {Path("/tmp"), HOST_TEMP},
            "unreviewed hosted layout")
    run, attempt = env["GITHUB_RUN_ID"], env["GITHUB_RUN_ATTEMPT"]
    require(re.fullmatch("[1-9][0-9]{0,19}", run) and re.fullmatch("[1-9][0-9]{0,8}", attempt),
            "invalid hosted run identity")
    require(not any(name.startswith("LD_") and value for name, value in env.items())
            and not env.get("GLIBC_TUNABLES"), "custom loader environment")
    output = Path(env["GITHUB_OUTPUT"])
    require(output.parent == HOST_TEMP / "_runner_file_commands"
            and output.name.startswith("set_output_") and output.resolve(strict=True) == output
            and stat.S_ISREG(output.lstat().st_mode) and output.stat().st_size == 0,
            "unreviewed capture output channel")
    return head, int(run), int(attempt), output


def git(*args):
    # Git output and source paths are never placed in diagnostics.
    return identity.git(*args)


def candidate_evidence(base, head, run, attempt):
    require(git("rev-parse", "HEAD") == head and re.fullmatch("[0-9a-f]{40}", base)
            and base != head and not git("status", "--porcelain", "--untracked-files=normal"),
            "candidate checkout differs")
    git("merge-base", "--is-ancestor", base, head)
    tree, base_tree = git("rev-parse", head + "^{tree}"), git("rev-parse", base + "^{tree}")
    require(all(re.fullmatch("[0-9a-f]{40}", value) for value in (tree, base_tree)),
            "invalid candidate source tree identity")
    target = ROOT / "target"
    report_dir = target / "asr-revisions"
    report_bytes = bounded_bytes(report_dir / "report.json", MAX_REPORT)
    report = json.loads(report_bytes)
    require(type(report["protocol"]) is int and report["protocol"] == 2
            and report["revisions"] == {"candidate": head, "base": base}
            and report["harness_sha256"] == identity.file_digest(ROOT / "scripts/asr-revision-probe.rs"),
            "candidate report source differs")
    ASR.check(report)  # Never replace the existing physical gate.
    receipt = report["build_receipts"]["candidate"]
    log = bounded_bytes(report_dir / "candidate-build.jsonl", MAX_BUILD_LOG)
    require(receipt["revision"] == head and receipt["tree"] == tree
            and receipt["target"] == "asr_revision_probe"
            and receipt["build_jsonl_sha256"] == digest(log), "candidate build receipt differs")
    manifest = Path(receipt["command"][3])
    source = manifest.parent
    require(manifest.name == "Cargo.toml" and source.name == "candidate"
            and source.parent.name.startswith("gigastt-asr-revisions-")
            and source.parent.parent == Path(tempfile.gettempdir()).resolve()
            and source.resolve() == source and not source.exists(), "candidate build source layout differs")
    role_target, command = ASR.build_role_args(source, target, "candidate", head)
    require(command == receipt["command"], "candidate build command differs")
    artifacts = [json.loads(line) for line in log.splitlines() if line.startswith(b"{")]
    executable = ASR.dedicated_executable(artifacts, source, role_target, manifest_tree=ROOT)
    require(sum(row.get("reason") == "compiler-artifact" and row.get("executable") == str(executable)
                and row.get("profile", {}).get("test") is True for row in artifacts) == 1,
            "indirect candidate executable path")
    data = bounded_bytes(executable, MAX_ELF)
    elf_hash = digest(data)
    require(elf_hash == report["binary_sha256"]["candidate"] == receipt["binary_sha256"],
            "candidate executable differs")
    physical_bytes = bounded_bytes(target / "performance-identity/asr.json", identity.MAX_RECEIPT)
    physical = json.loads(physical_bytes)
    require(set(physical) == {"schema", "role", "head", "tree", "base", "base_tree", "run", "attempt", "software"}
            and type(physical["schema"]) is int and physical["schema"] == 1 and physical["role"] == "asr"
            and type(physical["run"]) is int and type(physical["attempt"]) is int
            and (physical["head"], physical["tree"], physical["base"], physical["base_tree"]) ==
            (head, tree, base, base_tree) and (physical["run"], physical["attempt"]) == (run, attempt)
            and physical["software"]["native_ort"] == identity.ORT_STATIC,
            "current physical ASR receipt unavailable or differs")
    software = physical["software"]
    require(set(software) == {"image", "tools", "packages", "models", "native_ort", "cache_action",
                             "env", "cpu", "affinity", "quota"}
            and software["models"] == {f"{head}/{name}": checksum for head, files in ASR.ASSETS["models"].items()
                                        for name, checksum in files.items()}
            and all(re.fullmatch("[0-9a-f]{64}", software[key])
                    for key in ("packages", "cache_action", "env", "cpu", "native_ort"))
            and type(software["image"]) is list and len(software["image"]) == 2
            and all(isinstance(value, str) and 0 < len(value) <= 128 for value in software["image"])
            and type(software["tools"]) is list and len(software["tools"]) == 7
            and all(type(tool) is list and len(tool) == 2
                    and all(re.fullmatch("[0-9a-f]{64}", value) for value in tool) for tool in software["tools"])
            and type(software["affinity"]) is int and software["affinity"] > 0
            and type(software["quota"]) is list and bool(software["quota"])
            and all(re.fullmatch(r"root-unlimited|(?:max|[1-9][0-9]*) [1-9][0-9]*", value)
                    for value in software["quota"]), "invalid physical software identity")
    require(identity.native_ort("asr", True) == identity.ORT_STATIC, "current static ORT identity differs")
    # The physical record already verified the actual pinned static ORT link.
    # Only digests are emitted; paths and model/report contents stay local.
    attestation = {
        "schema": 1, "role": "asr-candidate-physical", "repository": REPOSITORY,
        "workflow": identity.WORKFLOW, "run": run, "attempt": attempt,
        "head": head, "tree": tree, "base": base, "base_tree": base_tree,
        "elf_sha256": elf_hash, "elf_size": len(data),
        "cargo_lock_sha256": identity.file_digest(ROOT / "Cargo.lock"),
        "harness_sha256": report["harness_sha256"],
        "assets_sha256": identity.file_digest(ASR.ASSETS_FILE),
        "build_receipt_sha256": digest(log), "report_sha256": digest(report_bytes),
        "physical_receipt_sha256": digest(physical_bytes),
        "static_ort_sha256": identity.ORT_STATIC,
    }
    return data, attestation, source


def review_elf_bytes(data, source):
    require(64 <= len(data) <= MAX_ELF and data[:7] == b"\x7fELF\x02\x01\x01"
            and struct.unpack_from("<HHI", data, 16) in ((2, 62, 1), (3, 62, 1)),
            "candidate is not reviewed Linux x86-64 ELF")
    # This catches obvious accidental disclosure, not arbitrary steganography.
    # Never examine ambient token values, print matched text, or claim a scan
    # proves a binary from unreviewed source safe to publish.
    allowed = [str(HOST_ROOT).encode(), b"/home/runner/.cargo/registry/src",
               b"/home/runner/.rustup/toolchains", b"/home/runner/.cache/ort.pyke.io",
               str(HOST_TEMP).encode(), str(source).encode()]
    for match in re.finditer(rb"(?:/home/|/Users/|/root/|/run/user/|/mnt/|/media/|/tmp/|/var/tmp/|/private/var/|/Volumes/|/opt/homebrew/|/workspace/|/workspaces/|[A-Za-z]:\\Users\\)[^\x00-\x20\x7f-\xff\"'<>;,)]+", data):
        value = match.group()
        require(any(value == path or value.startswith(path + b"/") for path in allowed)
                and not any(part in value for part in (b"/.ssh", b"/.aws", b"/.netrc",
                                                      b"/.git/credentials", b"/.config/gcloud", b"/.env")),
                "private or non-hosted path-like ELF content")
    sensitive = (
        rb"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})",
        rb"(?:AKIA|ASIA)[A-Z0-9]{16}",
        rb"sk-[A-Za-z0-9_-]{24,}",
        rb"eyJ[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{12,}",
        rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----\r?\n[A-Za-z0-9+/=]{32,}",
        rb"(?i)authorization: ?bearer [A-Za-z0-9_.+-]{24,}",
    )
    require(not any(re.search(pattern, data) for pattern in sensitive),
            "credential-like ELF content")


def trusted_system_file(path):
    resolved = path.resolve(strict=True)
    require(resolved.is_relative_to(Path("/usr/lib")) or resolved.is_relative_to(Path("/usr/lib64"))
            or resolved.is_relative_to(Path("/lib")) or resolved.is_relative_to(Path("/lib64")),
            "non-system dynamic library")
    info = resolved.stat()
    require(stat.S_ISREG(info.st_mode) and info.st_uid == 0 and not info.st_mode & 0o022
            and 0 < info.st_size <= MAX_ELF, "untrusted system dynamic library")
    return resolved


def system_digest(path):
    before = path.stat()
    value = identity.file_digest(path)
    after = path.stat()
    require((before.st_ino, before.st_size, before.st_mtime_ns) ==
            (after.st_ino, after.st_size, after.st_mtime_ns), "native file changed during capture")
    return value


def native_command(*args):
    output = subprocess.check_output(args, env={"PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C"},
                                     stderr=subprocess.DEVNULL, text=True, timeout=10)
    require(len(output) <= 256 * 1024, "native inspection output exceeds bound")
    return output


def needed(output):
    require("(RPATH)" not in output and "(RUNPATH)" not in output, "unreviewed dynamic search path")
    names = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", output)
    require(len(names) == output.count("(NEEDED)") == len(set(names)) <= 64
            and all(re.fullmatch(SONAME, name) and "onnxruntime" not in name.lower() for name in names),
            "unreviewed dynamic dependencies")
    return names


def loader_paths(output, *, loader_sha256=None):
    found = {}
    saw_loader = saw_vdso = False
    main_address = None
    for index, line in enumerate(output.splitlines()):
        main = re.fullmatch(r"\t \(0x([0-9a-f]{16})\)", line)
        if main is not None:
            require(index == 0 and loader_sha256 == MAIN_TRACE_LOADER_SHA256 and int(main[1], 16) != 0,
                    "unreviewed loader main mapping")
            main_address = int(main[1], 16)
            continue
        row = line.strip()
        if main_address is not None:
            address = re.search(r"\(0x([0-9a-f]+)\)$", row)
            require(address is not None and int(address[1], 16) != main_address,
                    "ambiguous loader main mapping")
        if re.fullmatch(r"linux-vdso\.so\.1 \(0x[0-9a-f]+\)", row):
            require(not saw_vdso, "duplicate loader virtual dependency")
            saw_vdso = True
        elif re.fullmatch(re.escape(LOADER) + r" \(0x[0-9a-f]+\)", row):
            require(not saw_loader, "duplicate loader identity")
            saw_loader = True
        else:
            match = re.fullmatch(f"({SONAME}) => (/[^ ]+) " + r"\(0x[0-9a-f]+\)", row)
            require(match is not None and match[1] not in found and len(found) < 64,
                    "unreviewed loader resolution")
            found[match[1]] = Path(match[2])
    require(saw_loader and saw_vdso and found, "incomplete native loader closure")
    return found


def native_closure(executable):
    readelf = Path("/usr/bin/readelf")
    info = readelf.stat()
    require(stat.S_ISREG(info.st_mode) and info.st_uid == 0 and not info.st_mode & 0o022,
            "untrusted ELF inspection tool")
    interpreter = re.findall(r"Requesting program interpreter: ([^\]]+)\]",
                             native_command(str(readelf), "-lW", str(executable)))
    require(interpreter == [LOADER], "unreviewed ELF interpreter")
    direct = needed(native_command(str(readelf), "-dW", str(executable)))
    require(direct, "missing native direct dependencies")
    loader = trusted_system_file(Path(LOADER))
    loader_sha256 = system_digest(loader)
    paths = loader_paths(native_command(LOADER, "--list", str(executable)), loader_sha256=loader_sha256)
    require(trusted_system_file(Path(LOADER)) == loader and system_digest(loader) == loader_sha256,
            "native loader changed during inspection")
    require(set(direct) <= paths.keys() | {Path(LOADER).name}, "unresolved direct dependencies")
    hashes = {}
    total = 0
    for name, path in sorted(paths.items()):
        library = trusted_system_file(path)
        total += library.stat().st_size
        require(total <= 256 * 1024 * 1024, "dynamic closure exceeds byte bound")
        transitive = needed(native_command(str(readelf), "-dW", str(library)))
        require(set(transitive) <= paths.keys() | {Path(LOADER).name},
                "incomplete transitive native closure")
        hashes[name] = system_digest(library)
    require(trusted_system_file(Path(LOADER)) == loader and system_digest(loader) == loader_sha256,
            "native loader changed during inspection")
    return {"interpreter": {"soname": Path(LOADER).name, "sha256": loader_sha256},
            "needed": direct, "resolved_sha256": hashes, "readelf_sha256": system_digest(readelf)}


def publish_capture(data, attestation, source, destination, output):
    parent = destination.parent
    require(parent.parent.is_dir() and parent.parent.resolve(strict=True) == parent.parent,
            "unreviewed capture target")
    parent.mkdir(exist_ok=True)
    require(parent.resolve(strict=True) == parent and not destination.exists() and not destination.is_symlink(),
            "capture destination not fresh")
    owned = False
    try:
        with tempfile.TemporaryDirectory(prefix=".capture-", dir=parent) as temp:
            stage = Path(temp) / "payload"
            stage.mkdir()
            binary = stage / "candidate.elf"
            binary.write_bytes(data)
            binary.chmod(0o600)
            require(digest(bounded_bytes(binary, MAX_ELF)) == attestation["elf_sha256"],
                    "captured executable differs")
            review_elf_bytes(data, source)
            attestation = {**attestation, "native": native_closure(binary)}
            require(digest(bounded_bytes(binary, MAX_ELF)) == attestation["elf_sha256"],
                    "captured executable changed during native inspection")
            record = json.dumps(attestation, sort_keys=True).encode() + b"\n"
            require(len(record) <= identity.MAX_RECEIPT, "capture attestation exceeds bound")
            (stage / "attestation.json").write_bytes(record)
            require(not destination.exists() and not destination.is_symlink(), "capture destination became occupied")
            stage.rename(destination)
            owned = True
        require(output.stat().st_size == 0, "capture output channel changed")
        with output.open("r+") as channel:
            try:
                channel.write("captured=true\n")
                channel.flush()
                os.fsync(channel.fileno())
            except OSError:
                channel.seek(0)
                channel.truncate()
                raise
    except (OSError, Unavailable):
        if owned:
            # Remove only the two files this invocation created.
            (destination / "candidate.elf").unlink(missing_ok=True)
            (destination / "attestation.json").unlink(missing_ok=True)
            destination.rmdir()
        raise


def capture(base):
    try:
        head, run, attempt, output = hosted_context(os.environ)
        data, attestation, source = candidate_evidence(base, head, run, attempt)
        destination = ROOT / "target/asr-baseline-capture" / f"{run}-{attempt}"
        publish_capture(data, attestation, source, destination, output)
    except (Unavailable, identity.NotIdentical, OSError, ValueError, KeyError, TypeError, IndexError,
            AttributeError, subprocess.SubprocessError) as error:
        # Uncertainty is not a performance failure; don't print paths, data,
        # exception values or subprocess arguments.
        print(f"ASR capture unavailable ({type(error).__name__}); physical gate unchanged.")
        return
    print("Captured one exact physical ASR candidate; no baseline reuse attempted.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    capture(parser.parse_args().base)
