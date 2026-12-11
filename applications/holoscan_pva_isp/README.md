<!-- SPDX-FileCopyrightText: Copyright (c) 2026 RidgeRun, LLC. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Holoscan SDK 5 + PVA ISP

This application integrates RidgeRun PVA ISP with Holoscan SDK 5. The PVA
operator is a generic CUDA-tensor processing block; it does not assume a
particular camera, device node, or input source.

The repository provides two executable graphs:

```text
V4L2UserPtrSourceOp -> PvaIspOp -> DrmDisplayOp (NV12)
RawFileSourceOp -> RawBayerAlignerOp -> PvaIspOp -> FileSinkOp
```

`V4L2UserPtrSourceOp` is a generic USERPTR source. Its default RG10 mode emits
the uint16 Bayer tensor used by this application, while other negotiated V4L2
formats are emitted using their native uint8 layout. `RawFileSourceOp` only
reads fixed-size byte records; `RawBayerAlignerOp` owns the application-specific
uint16-le or packed-RG10 decode before the same PVA operator contract:

```text
input:  CUDA uint16 [height, width, 1]
output: CUDA uint8  [height + height/2, width] (NV12 bytes)
```

Both PVA boundaries are registered as external CUDA frames. The live path uses
CUDA-visible V4L2 USERPTR buffers, and the file source emits a CUDA tensor after
its file-I/O staging step. The live display conversion is CUDA-only and writes
directly into the exclusive DRM/KMS scanout buffer. The file sink performs one explicit final
CUDA-to-host transfer because the operating system file API accepts host
addresses; no host tensor is inserted inside the processing graph.

Here, CUDA-only describes the tensor and operator contract, not a promise that
every allocation resides in VRAM. Direct V4L2 USERPTR requires a CPU virtual
address, so the live source uses CUDA-mapped pinned memory and exposes its
device alias. The validated PVA external-buffer path likewise uses a rotating
CUDA-mapped output pool. This avoids host tensors and payload copies between
operators; replacing it with pure `cudaMalloc()` storage would no longer be a
valid direct USERPTR path and is not the allocation model validated by the PVA
SDK example.

The live display path does not allocate a BGRA tensor. `DrmDisplayOp` configured
with NV12 input
launches the NV12-to-BGRA conversion directly into the CUDA-accessible DRM
framebuffer, eliminating the previous BGRA intermediate and separate
BGRA-to-DRM copy.

## Requirements

- Holoscan SDK 5.0.0 or newer compatible with the repository.
- RidgeRun PVA ISP headers and library with the external CUDA frame API.
- `yaml-cpp` development files.
- CUDA toolkit and CMake 4.0 or newer.
- A compatible V4L2 camera for the live graph.

## Configure and build

The repository root already finds Holoscan SDK. Configure its prefix through
the normal CMake search path if it is not installed in a default location.
The PVA installation is provided separately through `PVA_ISP_ROOT`:

```bash
cd ~/holoscan-ridgerun

cmake -S . -B build \
  -DAPP_holoscan_pva_isp=ON \
  -DPVA_ISP_ROOT=/path/to/pva-isp-install \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build \
  --target holoscan_pva_isp holoscan_pva_isp_file \
  -j"$(nproc)"
```

If Holoscan SDK is in a non-default prefix, add it to `CMAKE_PREFIX_PATH`:

```bash
cmake -S . -B build \
  -DCMAKE_PREFIX_PATH=/path/to/holoscan-sdk \
  -DAPP_holoscan_pva_isp=ON \
  -DPVA_ISP_ROOT=/path/to/pva-isp-install
```

The binaries are generated under:

```text
build/applications/holoscan_pva_isp/cpp/holoscan_pva_isp
build/applications/holoscan_pva_isp/cpp/holoscan_pva_isp_file
```

## Validate the graphs

Validation compiles the graph without opening the camera, DRM, or input file:

```bash
./build/applications/holoscan_pva_isp/cpp/holoscan_pva_isp \
  --parameters /path/to/parameters.yaml \
  --device /dev/videoX \
  --drm-device /dev/dri/cardX \
  --validate

./build/applications/holoscan_pva_isp/cpp/holoscan_pva_isp_file \
  --input /path/to/frame.raw \
  --parameters /path/to/parameters.yaml \
  --validate
```

## Live V4L2 capture

Inspect the available camera nodes first:

```bash
v4l2-ctl --list-devices
media-ctl -d /dev/media0 -p
```

Select the detected V4L2 node, the matching sensor mode, and the DRM card
explicitly for the target platform:

```bash
./build/applications/holoscan_pva_isp/cpp/holoscan_pva_isp \
  --parameters /path/to/parameters.yaml \
  --device /dev/videoX \
  --drm-device /dev/dri/cardX \
  --sensor-mode N \
  --width 1920 --height 1080 --fps 30 \
  --sensor-gain 64 --exposure-us 15649 \
  --duration 30
```

The source applies Tegra-private controls when `--sensor-mode` is nonnegative;
mode `0` is valid. Use `--sensor-mode -1` for a generic V4L2 device. The
application's PVA path still selects the Bayer format required by its YAML
profile, while the reusable source itself is not limited to RG10.

## RAW file replay

The application accepts either little-endian uint16 samples or standard
four-pixels-in-five-bytes packed RG10. `RawFileSourceOp` is format agnostic and
is configured only with the byte count per record. `RawBayerAlignerOp` performs
the selected decode on CUDA. The file is checked to contain an integer number
of encoded frames before the graph starts:

```bash
./build/applications/holoscan_pva_isp/cpp/holoscan_pva_isp_file \
  --input /path/to/input.raw \
  --format u16-le \
  --parameters /path/to/parameters.yaml \
  --output /path/to/output.nv12 \
  --width 1920 --height 1080 --fps 30 --frames 1
```

For packed input, use `--format rg10-packed`. The dimensions must contain
complete groups of four pixels.

## Tuning

The YAML profile is supplied by the deployment and is not tied to a camera
model. Its manual white-balance gains must be calibrated with a neutral target
under the final lighting. Camera gain and exposure are supplied through the
V4L2 source options; the auto-exposure section in the YAML is not a feedback
controller yet.

Generated RAW, NV12, PNG, MP4, and profiler outputs should remain in temporary
or local test directories and should not be committed unless requested.
