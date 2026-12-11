# VideoConvertOp

`VideoConvertOp` is a reusable Holoscan SDK (HSDK) 5 CUDA operator for
converting uncompressed video Tensors between common pixel formats. It keeps
the input and output on the GPU and uses the runtime CUDA stream.

Configure `input_format` as `VideoFormat::kNv12` and `output_format` as
`VideoFormat::kBgra8` or `VideoFormat::kRgba8` when converting NV12 to an RGB
family format. A separate NV12-only conversion operator is not required.
Both supported contiguous NV12 tensor layouts are accepted without changing
the payload.

Supported formats are:

- `GRAY8`
- `RGB` and `BGR`
- `RGBA` and `BGRA`
- packed 4:2:2 `YUYV` and `UYVY`
- single-allocation 4:2:0 `NV12`

BT.601 and BT.709 matrices are available with limited or full range. Converting
a format to itself forwards the original `Sample<Tensor>` without allocating
or copying the payload.

## Tensor layouts

| Format | CUDA Tensor layout |
| --- | --- |
| GRAY8 | `uint8 [height,width,1]` |
| RGB/BGR | `uint8 [height,width,3]` |
| RGBA/BGRA | `uint8 [height,width,4]` |
| YUYV/UYVY | `uint8 [height,width,2]` |
| NV12 | `uint8 [height + height/2,width]` or `uint8 [height + height/2,width,1]` |

YUYV and UYVY require an even width. NV12 requires even width and height. The
operator handles format conversion only: scaling, cropping, deinterlacing,
framerate adjustment and Bayer demosaicing are separate operations.

## C++ integration

```cpp
#include "video_convert/video_convert.hpp"

using holoscan::ops::VideoConvertConfig;
using holoscan::ops::VideoConvertOp;
using holoscan::ops::VideoColorMatrix;
using holoscan::ops::VideoColorRange;
using holoscan::ops::VideoFormat;

const auto convert = graph.op<VideoConvertOp>(
    "convert",
    VideoConvertConfig{
        .width = 1920,
        .height = 1080,
        .input_format = VideoFormat::kNv12,
        .output_format = VideoFormat::kBgra8,
        .color_matrix = VideoColorMatrix::kBt709,
        .color_range = VideoColorRange::kLimited,
        .cuda_device = 0,
    });
```

Bind `convert.output` to the selected CUDA device in the application's
`CompileOptions`. The operator allocates output from the compiled runtime pool
and propagates capture, frame and trace metadata. Select the matrix and range
that match the producer's video specification.
