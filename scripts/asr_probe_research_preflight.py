"""Read-only exact-dispatch and restored-model guards for the research job."""
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
from asr_probe_qualification import SOURCE, TREE

BRANCH = "refs/heads/research/asr-dedicated-probe"
EXPECTED_FILES = {
    ".github/workflows/ci.yml",
    "scripts/asr-performance.py",
    "scripts/asr_probe_qualification.py",
    "scripts/asr_probe_research_preflight.py",
    "scripts/encrypt-asr-probe-research.py",
    "scripts/install-asr-probe-research-age.sh",
    "scripts/test_asr_probe_qualification.py",
}


def dispatch(env, git):
    head = env.get("EXPECTED_HEAD_SHA", "")
    if (env.get("GITHUB_REPOSITORY") != "ekhodzitsky/gigastt"
            or env.get("GITHUB_RUN_ATTEMPT") != "1"
            or env.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or env.get("GITHUB_REF") != BRANCH
            or env.get("BASE_SHA") != SOURCE
            or re.fullmatch(r"[0-9a-f]{40}", head) is None
            or head == SOURCE or env.get("GITHUB_SHA") != head):
        raise ValueError("unexpected research dispatch")
    if (git("rev-parse", "HEAD") != head
            or git("rev-list", "--parents", "-n", "1", "HEAD") != f"{head} {SOURCE}"
            or git("rev-parse", f"{SOURCE}^{{tree}}") != TREE
            or set(git("diff", "--name-only", SOURCE, "HEAD").splitlines()) != EXPECTED_FILES
            or git("status", "--porcelain", "--untracked-files=all")):
        raise ValueError("unexpected research checkout")


def verify_cached_models(cache, asr):
    for head in asr.HEADS:
        asr.require_no_manifest(cache / head, head)
    asr.verify_model_files(cache)


def main():
    if sys.argv[1:] == ["--dispatch"]:
        dispatch(os.environ, lambda *args: subprocess.check_output(
            ["git", *args], text=True, stderr=subprocess.PIPE).strip())
        if os.uname().machine != "x86_64" or sys.platform != "linux":
            raise ValueError("unexpected research host")
    elif len(sys.argv) == 3 and sys.argv[1] == "--models":
        spec = importlib.util.spec_from_file_location("asr", Path(__file__).with_name("asr-performance.py"))
        asr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(asr)
        verify_cached_models(Path(sys.argv[2]), asr)
    else:
        raise ValueError("unknown research preflight action")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        raise SystemExit("ASR research preflight failed")
