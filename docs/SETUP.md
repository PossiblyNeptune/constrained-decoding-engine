# Setup

## What you need

| Tool | Why | Check |
|---|---|---|
| C++17 compiler (MSVC 2019+, or MinGW-w64 GCC 9+, or Clang) | builds the core | `cl` or `g++ --version` |
| CMake 3.18+ | build system | `cmake --version` |
| Python 3.9+ | bindings, demos, model code | `python --version` |
| Git | version control | `git --version` |
| (later) NVIDIA GPU + CUDA | only for CPU/GPU overlap experiments | `nvidia-smi` |

A small model runs on CPU, so a GPU is not needed until stage 7.

## Windows

1. Install **Visual Studio Build Tools** (workload: "Desktop development with
   C++"). This gives MSVC and CMake support. Alternatively install MinGW-w64.
2. Install CMake from cmake.org, or `pip install cmake` inside the venv.
3. From the project folder, in a **Developer PowerShell for VS** (so `cl` is on
   PATH), run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```

The build uses Ninja with the MSVC `cl` compiler, so it must run in the Developer PowerShell (a normal PowerShell has no `cl` and the build fails). The script checks tools, creates `.venv`, installs dependencies, builds the
extension, runs the tests. It is untested on your machine, so read it first and
report any failure.

### Manual steps (if the script fails)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -U pip
pip install cmake ninja pybind11 scikit-build-core numpy pytest
pip install .          # builds the C++ extension
pytest
python examples\toy_demo.py
```

C++-only build and tests:

```powershell
cmake -S . -B build -DCD_BUILD_PYTHON=OFF
cmake --build build --config Release
build\Release\test_core.exe
build\Release\bench_mask.exe
```

(With MinGW/Ninja the executables are directly under `build\`.)

## WSL2 (recommended if Windows blocks the compiled extension)

If `pytest` fails with "An Application Control policy has blocked this file",
Windows (Smart App Control or a managed policy) refuses to load unsigned
binaries you build. Linux programs inside WSL2 are not subject to that rule.

1. Administrator PowerShell: `wsl --install`, restart, create the Ubuntu user.
2. In Ubuntu: `sudo apt update && sudo apt install -y build-essential python3-venv python3-dev git rsync`
3. Copy the project into the Linux home (building under /mnt/c is slow):
   `rsync -a --exclude .venv --exclude build "/mnt/c/Users/Anirudh Chaitanya/Documents/acad/constrained_decoding" ~/`
4. `cd ~/constrained_decoding && bash scripts/setup_linux.sh`
5. Edit with VS Code: install the "WSL" extension, then run `code .` in Ubuntu.

The WSL copy becomes the working copy. Back it up with git (push to GitHub).
The script uses `.venv-linux` so it never touches the Windows `.venv`.

## Linux

```bash
bash scripts/setup_linux.sh
source .venv/bin/activate
```

## Rebuilding after C++ changes

`pip install .` again, or for an editable dev loop:
`pip install -e . --no-build-isolation -Ceditable.rebuild=true`
(requires `scikit-build-core`, `pybind11`, `cmake` already in the venv).

## Sanitizers (Linux/WSL, GCC/Clang)

```bash
cmake -S . -B build-asan -DCD_BUILD_PYTHON=OFF -DCD_SANITIZE=ON
cmake --build build-asan && ./build-asan/test_core
```

## Keeping the WSL copy in sync with the Windows folder

An agent that can only see the Windows folder edits files there. Pull them into WSL with
`bash scripts/sync_from_windows.sh --dry-run` (preview) then without the flag. It never
deletes, and skips files that are newer in WSL. Afterwards rebuild: `pip install .`.

## Stage 1+ dependencies (not installed by default)

```bash
bash scripts/setup_linux.sh --with-llm      # CPU torch + transformers + tokenizers
```

(Equivalent by hand: `pip install torch --index-url https://download.pytorch.org/whl/cpu`,
then `pip install transformers tokenizers huggingface_hub`.)

Pick a small open-weight model from Hugging Face (for example a ~0.5B
instruction model) and keep downloaded weights in `models/` (gitignored).

## Verified vs not verified

Verified (Linux VM, GCC 11, CMake 4.5, Python 3.10): C++ build, C++ tests,
`pip install .`, pytest (3 passed), toy demo.
Not verified: anything on your Windows machine itself. I could not run the
Windows toolchain from here.
