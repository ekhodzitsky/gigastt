"""Stage a pinned Swatinem restore-only derivative in Git-owned runner metadata."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
from urllib.request import urlopen

UPSTREAM = "d1527c8f67ef9af357290475d4af4b0fab8f12e0"
FILES = {
    "action.yml": "0bf18e525796c2e43b4cccbc5c914e745de700a4e56735f53a8f1b0e6504aa2a",
    "package.json": "8d39d895892e02b5a126275333f2232db56cd2b2bb5820436e304dbdb0205567",
    "dist/cache-BzPKClMA.js": "26316c66ab896374aeb8f618f49bf224cd3e66a0b779171fe0c0fa6e1516c3d1",
    "dist/cache-Dl81DHPs.js": "86ab541f44139ba8839857ff73407c447b2ab4da0e813865013c775fb8a3db44",
    "dist/cleanup-e3M0pm4f.js": "f7172929896dd424f825d9fd196013a5f3ce1b98b9aa3f5bd08697b03f8a5f03",
    "dist/restore.js": "fe663d7d2fa188abdba01be739acffc3fde7f66dfd579f9917a9e3e78c1e4e81",
    "dist/save.js": "7a067804c0f1f976cbb84d32cee9ceb5fffa6c5d4400c54ef378679f6fccff17",
    "dist/state-cjs-CkvFUaNy.js": "b40bca92da9b9268c64b65a20355d340a658c156cd5a225801a53be590c17140",
}
MAIN_POINT = b"            setCacheHitOutput(match);\n"
MAIN_ADDITION = b"""            if (!lookupOnly) {
                setOutput("restored-cache-key", restoreKey);
                setOutput("restored-cache-paths", JSON.stringify(config.cachePaths));
            }
"""
YAML_POINT = b"runs:\n"
YAML_ADDITION = b"""  restored-cache-key:
    description: 'Key returned by this completed restore.'
  restored-cache-paths:
    description: 'Exact ordered Swatinem cache paths for this restore.'
"""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fetch(name):
    with urlopen(f"https://raw.githubusercontent.com/Swatinem/rust-cache/{UPSTREAM}/{name}", timeout=10) as response:
        payload = response.read(7 * 1024 * 1024 + 1)
    require(len(payload) <= 7 * 1024 * 1024, "oversize pinned action asset")
    return payload


def stage(store, read):
    require(store.parent.is_dir() and store.parent.resolve() == store.parent.absolute()
            and not store.exists() and not store.is_symlink(), "unexpected local action destination")
    with ThreadPoolExecutor(max_workers=4) as threads:
        verified = dict(zip(FILES, threads.map(read, FILES), strict=True))
    require(all(sha256(body).hexdigest() == FILES[name] for name, body in verified.items()), "wrong upstream action bytes")
    require(verified["dist/restore.js"].count(MAIN_POINT) == 1
            and verified["action.yml"].count(YAML_POINT) == 1, "wrong action emission points")
    verified["dist/restore.js"] = verified["dist/restore.js"].replace(MAIN_POINT, MAIN_POINT + MAIN_ADDITION)
    verified["action.yml"] = verified["action.yml"].replace(YAML_POINT, YAML_ADDITION + YAML_POINT)
    store.mkdir()
    for name, body in verified.items():
        path = store / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(body)


if __name__ == "__main__":
    try:
        stage(Path(".git/powerset-cache-observed").absolute(), fetch)
    except (OSError, ValueError) as error:
        sys.exit(str(error))
