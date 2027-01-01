# Paste into one cell of a Kaggle notebook. Settings: Accelerator = GPU T4 x2, Internet = on. Push the branch first.
import subprocess

SCRIPT = r"""
set -euo pipefail
nvidia-smi --query-gpu=index,name,driver_version --format=csv
gpus=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
[ "$gpus" -ge 2 ] || { echo "FAILED: this needs 2 GPUs and found $gpus. Choose GPU T4 x2."; exit 1; }
# The GPUs that hBoost numbers are then those of nvidia-smi.
export CUDA_DEVICE_ORDER=PCI_BUS_ID

root=/tmp/several
rm -rf "$root" && mkdir -p "$root/tools" && cd "$root"
git clone -q -b multi-gpu https://github.com/Erik-BM/hboost hboost && cd hboost
git log --oneline -1
# What the branch started from, to compare its models with.
git worktree add -q --detach "$root/main" "$(git merge-base origin/main HEAD)"
git -C "$root/main" log --oneline -1

apt-get -qq update && apt-get -qq install -y g++-12 >/dev/null
export CUDA_HOME=/tmp/cuda-toolkit NVCC_PREPEND_FLAGS="-ccbin g++-12"
[ -x "$CUDA_HOME/bin/nvcc" ] || sh .github/cuda-toolkit.sh "$CUDA_HOME"

command -v cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal
export PATH="$HOME/.cargo/bin:$PATH"
pip install -q uv

# Each build has its own environment and its own target folder.
build() {
    cd "$1" && uv venv -q --clear .venv && . .venv/bin/activate \
        && uv pip install -q --group dev maturin numpy \
        && maturin develop --release -q \
        && (cd packages/cuda && maturin develop --release -q)
}
main_built=yes
(build "$root/main") || main_built=no
build "$root/hboost"

# Run everything, also after a failure, and say at the end what failed.
failed=""

echo "=== Rust GPU tests, among them those over several parts and GPUs"
cargo test --release -p hboost-core --features cuda --lib cuda -- --nocapture || failed="$failed rust"

echo "=== Python GPU tests"
pytest -q tests/test_device.py tests/test_cuda.py || failed="$failed python"

for device in cuda cuda:0,1; do
    echo "=== CPU against $device"
    python benchmarks/compare_devices.py --device "$device" --windows 20000 || failed="$failed compare($device)"
done

# Trains every case of compare_devices.py with the hBoost of one build, and writes their models.
cat > "$root/tools/dump.py" <<'EOF'
import json
import sys
from pathlib import Path

import compare_devices as c
import hboost

root, device, out, windows = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3], int(sys.argv[4])
used = [hboost]
if device != "cpu":
    import hboost_cuda

    used.append(hboost_cuda)
for module in used:
    if not Path(module.__file__).resolve().is_relative_to(root):
        sys.exit(f"{module.__name__} is {module.__file__}, not the one built in {root}")

models = {}
for name, kind, params, train_set, inputs, _ in c.cases(windows, 50, list(c.CASES)):
    trees = c.train(kind, params | {"device": device}, train_set, inputs)[-1]
    # All but the parameters: trees, bins and starting values.
    models[name] = {key: value for key, value in json.loads(trees).items() if key != "params"}
    print(f"{name}: {len(models[name]['trees'])} trees", flush=True)
Path(out).write_text(json.dumps(models))
EOF

cat > "$root/tools/same.py" <<'EOF'
import json
import sys
from pathlib import Path

before, after = (json.loads(Path(path).read_text()) for path in sys.argv[1:3])
wrong = sorted(before.keys() ^ after.keys())
for name in sorted(before.keys() & after.keys()):
    # As text, so that a number is the same only if all its bits are.
    old, new = before[name], after[name]
    parts = sorted(k for k in old | new if json.dumps(old.get(k)) != json.dumps(new.get(k)))
    print(f"{name}: {'DIFFERENT in ' + ', '.join(parts) if parts else 'the same'}")
    wrong += [name] if parts else []
if wrong or not before:
    sys.exit(f"not the same: {', '.join(wrong) or 'no cases'}")
EOF

echo "=== Models of cuda, before and after"
dump() {
    PYTHONPATH="$root/hboost/benchmarks" "$1/.venv/bin/python" "$root/tools/dump.py" "$1" cuda "$2" 20000
}
[ "$main_built" = yes ] \
    && dump "$root/main" "$root/tools/main.json" \
    && dump "$root/hboost" "$root/tools/branch.json" \
    && python "$root/tools/same.py" "$root/tools/main.json" "$root/tools/branch.json" \
    || failed="$failed same-as-main"

# Runs device.py twice for every size and device, keeps the best time and samples the memory of each GPU.
cat > "$root/tools/speed.py" <<'EOF'
import json
import subprocess
import sys
import time

QUERY = ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]


def run(device, strategy, windows):
    command = [sys.executable, "benchmarks/device.py", "--device", device, "--strategy", strategy]
    command += ["--windows", str(windows)]
    # The process only trains once, so what its GPUs hold at most, they hold during the fit.
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    peak = {}
    while process.poll() is None:
        for line in subprocess.run(QUERY, capture_output=True, text=True, check=True).stdout.splitlines():
            index, used = (int(part) for part in line.split(","))
            peak[index] = max(used, peak.get(index, 0))
        time.sleep(0.05)
    out = process.stdout.read()
    if process.returncode:
        raise RuntimeError(f"{' '.join(command)} failed")
    print(out.strip(), f"peak MiB {peak}", flush=True)
    return json.loads(out)["rounds_s"], peak


failed = []
for strategy in ("trajectory", "step"):
    best, peaks = {}, {}
    for windows in (100_000, 500_000):
        for device in ("cuda:0", "cuda:0,1"):
            try:
                runs = [run(device, strategy, windows) for _ in range(2)]
            except RuntimeError as e:
                print(e, flush=True)
                failed.append(f"{strategy} on {device} with {windows}")
                continue
            best[device, windows] = min(seconds for seconds, _ in runs)
            peaks[device, windows] = {gpu: max(peak[gpu] for _, peak in runs) for gpu in runs[0][1]}
    if len(best) < 4:
        continue
    one, two = best["cuda:0", 500_000], best["cuda:0,1", 500_000]
    faster = two < one
    print(f"{'ok' if faster else 'FAILED'}: {strategy}, 500000 windows: {one} s on one GPU, {two} s on two")
    if not faster:
        failed.append(f"{strategy} is not faster on two")
    if strategy == "step":
        grown = peaks["cuda:0", 500_000][0] - peaks["cuda:0", 100_000][0]
        for gpu in (0, 1):
            more = peaks["cuda:0,1", 500_000][gpu] - peaks["cuda:0,1", 100_000][gpu]
            small = 0 < more <= 0.6 * grown
            print(f"{'ok' if small else 'FAILED'}: GPU {gpu} of two grows by {more} MiB, one GPU alone by {grown} MiB")
            if not small:
                failed.append(f"memory of GPU {gpu}")
if failed:
    sys.exit(f"FAILED: {', '.join(failed)}")
EOF

echo "=== One GPU against two: time and memory"
python "$root/tools/speed.py" || failed="$failed speed-or-memory"

echo "failed:${failed:- nothing}"
"""

subprocess.run(["bash", "-c", SCRIPT], check=True)
