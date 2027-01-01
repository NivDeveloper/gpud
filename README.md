# gpud

**A minimal GPU compute abstraction for C++20.**

GPUD separates numerical code from GPU APIs through a small `Device`
interface: allocate buffers, transfer data, compile kernels and dispatch work.
Its core public interface uses only standard C++ types; backends are
separately compiled static libraries.

## Why gpud?

- **Small compute API:** `alloc`, `write`, `read`, `compile` and `run`.
- **Explicit ownership:** RAII resources and per-device kernel caching, without
  a global initialization/shutdown protocol.
- **Asynchronous execution:** dispatch tickets, submission and completion
  tracking, waits, and optional GPU batch timing.
- **Compute/render interoperability:** native buffer integration and a
  pull-model `BufferSource` protocol for zero-copy rendering.
- **Testability:** a mock backend and shared conformance tests across supported
  backends.

GPUD is the execution layer for [tensor](https://github.com/NivDeveloper/tensor)
and supports the compute/render integration in
[simview](https://github.com/NivDeveloper/simview).

## Backends

| Backend | Status | Kernel dialect |
| --- | --- | --- |
| Vulkan | Implemented; macOS through MoltenVK | Slang (`slang-vulkan`) |
| SDL_GPU | Implemented; SPIR-V-capable SDL driver | Slang (`slang-slot`) |
| Mock | Implemented; storage and test double | No shader execution |
| CUDA | Unimplemented stub | — |
| Metal | Unimplemented stub | — |

This is an early-stage library. Kernel sources must match the backend's
`dialect()`; GPUD is an execution abstraction, not a shader translator.
The application selects and owns the device; consumers can share it.

## Build

```sh
git clone https://github.com/NivDeveloper/gpud.git
cd gpud
make
make test
```

Alternatively, use CMake:

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Requires CMake 3.24+ and C++20. The Vulkan backend fetches its build
dependencies (Khronos headers and volk) without linking a Vulkan SDK.
It builds by default where Vulkan development files are available; force
it with `-DGPUD_BACKEND_VULKAN=ON`. SDL_GPU builds when SDL3's CMake package
is available (system install or `CMAKE_PREFIX_PATH`).

Running GPU kernels requires a compatible driver. Vulkan needs version 1.2+
with buffer device addresses and timeline semaphores (macOS:
`brew install molten-vk`). SDL_GPU needs a SPIR-V-capable driver.
`slangc` is resolved at the first kernel compilation; `GPUD_SLANGC`
selects the executable. If no device is available, `try_open()` and
`open_default()` return null; `GPUD_LOG=1` provides diagnostics.

## Use from CMake

```cmake
include(FetchContent)
FetchContent_Declare(gpud
    GIT_REPOSITORY https://github.com/NivDeveloper/gpud.git
    GIT_TAG v0.10.1)
FetchContent_MakeAvailable(gpud)

target_link_libraries(app PRIVATE gpud::auto_)
```

Applications choose `gpud::auto_` or a specific backend, e.g. `gpud::vulkan`.
Libraries taking a `gpud::Device&` only need `gpud::gpud`; tests can link
`gpud::mock`. Releases use SemVer; pre-1.0 minor versions may break the API.

## Quick start

A minimal buffer round trip, independent of the selected backend:

```cpp
#include <gpud/Auto.h>
#include <array>

int main() {
    auto dev = gpud::open_default();
    if (!dev) return 1;

    std::array<float, 4> input = {1, 2, 3, 4};
    std::array<float, 4> output{};
    auto buf = dev->alloc(sizeof(input));

    dev->write(buf, input.data(), sizeof(input));
    dev->read(buf, output.data(), sizeof(output));

    return input == output ? 0 : 1;
}
```

For compute, compile a source in the selected dialect and pass the workgroup
count, scalar parameters and ordered buffer handles:

```cpp
// Kernel source must have stable storage for the device's lifetime.
const auto& kernel = dev->compile(kernel_source);
gpud::Buffer* buffers[] = {&output_buffer, &input_buffer};
auto ticket = dev->run(kernel, groups, scalars, buffers);
dev->wait(ticket);
```

See [the SAXPY conformance tests](tests/conformance_test.cpp) for complete
Slang kernels and dispatch code for both Vulkan and SDL_GPU.

## Documentation

| Resource | Contents |
| --- | --- |
| [Device.h](include/gpud/Device.h) | Buffer, kernel, device and synchronization contracts |
| [Design](docs/design.md) | API, ownership, packaging and backend selection |
| [Backend implementation](docs/backend-implementation.md) | Implementing a backend |
| [Conformance tests](tests/conformance_test.cpp) | Shared correctness tests |

## License

[MIT](LICENSE).
