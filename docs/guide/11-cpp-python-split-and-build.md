# The C++/Python split and the build

[Guide index](README.md)

## Who does what
```mermaid
flowchart TB
  subgraph Python
    API["HTTP API (FastAPI): OpenAI chat and completions, streaming"]
    ENG["engine loop: schedule, run, sample, update"]
    MODEL["model definition, weights, tokenizer"]
    REF["reference implementations of everything below"]
  end
  subgraph "C++ core (forge._core, nanobind)"
    KV["KV cache manager + prefix cache"]
    SCH["scheduler + priority lanes"]
    RING["glass-box event ring"]
    GR["grammar engine (xgrammar)"]
  end
  subgraph "CUDA ops (torch.ops.forge)"
    K["norms, RoPE, attention, FP8 GEMMs, sampler, bitmask, speculative verify"]
  end
  API --> ENG --> SCH --> KV
  SCH --> RING
  ENG --> K
  ENG --> GR
```

The host-side decisions (which request runs, which block holds which tokens) are C++, because they run every
step on the CPU while the GPU waits for the next plan. The GPU work is CUDA. Python keeps what changes often
and costs little per step: the API, the engine loop and the model definition.

## Every C++ part has a Python twin
`forge/reference/kv.py` and `forge/reference/scheduler.py` implement the same rules as the C++ classes. Both
write a decision log (every allocation, eviction, admission and pause, with its reason), and the tests replay
recorded and random workloads through both and require the two logs to be identical, byte for byte. A
command-line switch picks either one (`--kv-backend`, `--scheduler-backend`), and the benchmark measures both:
the host time per step and the effect on end-to-end numbers.

## The build
- **One build in a Linux container** (`docker/Dockerfile.dev`: CUDA 13, PyTorch 2.14, CMake, Ninja), for the
  development GPU (`sm_120`) and, on cloud runs, for that card's architecture only.
- **CMake** builds three things: `forge_core` (the C++ library), `forge._core` (its Python module, nanobind)
  and `forge/_ops.so` (the CUDA ops, registered with `TORCH_LIBRARY`). `pyproject.toml` drives it through
  scikit-build-core, so `pip install .` works.
- **Tests**: GoogleTest for the C++ core; pytest for everything else, with markers for GPU tests.
- **Sanitizers**: CMake presets build the C++ core with AddressSanitizer and UndefinedBehaviorSanitizer, and
  with ThreadSanitizer for the event ring; CI runs them with GCC and Clang. CUDA kernels go through
  compute-sanitizer (see [the kernels](05-kernels.md)).

## Where the code is
- `core/`: C++ headers and sources. `core_py/module.cpp`: the Python bindings.
- `ops/`: CUDA kernels and their registration. `CMakeLists.txt`, `CMakePresets.json`, `cmake/`.
- `forge/cpp_backend.py`: the Python classes that drive the C++ scheduler and KV manager.
