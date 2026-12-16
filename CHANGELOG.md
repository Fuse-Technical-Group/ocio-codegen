# [0.12.0](https://github.com/Fuse-Technical-Group/ocio-codegen/compare/v0.11.0...v0.12.0) (2026-12-16)


### Bug Fixes

* **bench:** time the kernel on the device with CUDA events ([0a87069](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/0a87069fbec7c80770d8568e52fd4d93f81ce74f))
* **breakpoints:** read a suffixed limit literal off the shader ([bf13c72](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/bf13c7291631066fc31b54a2a5a21ca9ac44ed03))
* **breakpoints:** read the gamut compressor's limit off OCIO's shader ([58b6c08](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/58b6c0832450a56e281e33233111c162bd93f7dd))
* **census:** refuse a transform OCIO fails on, and count its textures once ([9eedc35](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/9eedc35f512c037dc5f86cded394e32878215357))
* **cli:** fail one kernel's error without ending the sweep ([b2d74a8](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/b2d74a83c14215f386c9d05df89e552175e6d7f2))
* **transpiler:** refuse a static grading curve by name ([c7ea3f9](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/c7ea3f9b219de2a95ca2b864b4c9b0dcedd4d604))
* **transpiler:** write non-finite coefficients as CUDA expressions ([785d2b9](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/785d2b91daad1a0c9cdcdd6b067c93d79e9ce8b7))


### Features

* **bench:** time the kernel alone and name the driver and NVRTC ([e39d449](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/e39d449c71090c9cf18e32631143caef8174bad6))
* **census:** report the transpiler's verdict per transform ([4b32dfb](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/4b32dfbc366558c9ddf4a81720c2d1beb7ed09b6))
* **cli:** verify sweeps each kernel against the oracle ([e19f0bb](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/e19f0bbc13b2daf32875afa361e73cb9f3da5a70))
* **oracle:** report a comparison's margin against the tolerance ([138463e](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/138463eb594a9400bc41f31054bc4202a907c49a))

# [0.11.0](https://github.com/Fuse-Technical-Group/ocio-codegen/compare/v0.10.0...v0.11.0) (2026-12-16)


### Bug Fixes

* **cli:** refuse a chain file that is not UTF-8 text ([53ef930](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/53ef9303e2d13ae25c2db67792c563bb97bfe5e3))
* **cli:** refuse a non-finite number in a chain file ([8d7aaed](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/8d7aaed7684a3b301dc35934135935bfc17e2072))
* **transpiler:** launch a property left unset at its default ([c6b70e2](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/c6b70e21ccfb2373dbb472ad904d883c99c542c2))
* **transpiler:** name a uniform the reference's shader lacks ([fbf91ac](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/fbf91acfeda18a7439831794e51ba5d560e1b8c1))


### Features

* **api:** compile a chain of steps into one kernel ([4be7073](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/4be7073c078e64cfe687a1a55a6e4ff221cb2b7e))
* **cli:** compile a chain file with --chain ([0b7abb6](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/0b7abb699a616288c0fced9ffe08e3700a037d58))
* **transpiler:** take a config's dynamic properties as kernel arguments ([e063a98](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/e063a98d8099c9de73e3c397d7fca6ecd45bd763))

# [0.10.0](https://github.com/Fuse-Technical-Group/ocio-codegen/compare/v0.9.0...v0.10.0) (2026-12-16)


### Bug Fixes

* **cuda:** escape line breaks in the kernel's header ([2bfbf61](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/2bfbf61f12c2be7d9c83db1b20ca3134457aef4b))
* **cuda:** record each live argument's style ([6a956cc](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/6a956ccb24823e76f7da66d2e40f92cb500bb1b1))


### Features

* **api:** return the kernel record from the compile entry points ([3433d91](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/3433d916ab28dd739fcf70053924fe03eec9cb6d))

# [0.9.0](https://github.com/Fuse-Technical-Group/ocio-codegen/compare/v0.8.0...v0.9.0) (2026-12-15)


### Features

* run every node of a verified graph on the GPU, in full float32 ([8ea603c](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/8ea603c0179a194897512dfe8e467ff3a7edf441))
* verify the graph and the kernel on the bench GPU ([36ea5bd](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/36ea5bd6d4d422945ad5fdf6961243b036d8d8e7))

# [0.8.0](https://github.com/Fuse-Technical-Group/ocio-codegen/compare/v0.7.0...v0.8.0) (2026-12-15)


### Features

* **bench:** time both artifacts on the GPU and report the cheaper ([4e88c3d](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/4e88c3d2263eabc9b635cccb79d792f6ac7b566b))
* **bench:** time the graph under TensorRT-RTX beside TensorRT and CUDA ([f513f4a](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/f513f4a57f345aadba006e91acd34344920b26a3))
* **cli:** let compile write the graph, the kernel, or both ([e15fa99](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/e15fa99548ea7901959395fcc78ffe9fa994e82f))
* **cli:** name the graph flag --onnx, as --cuda names the kernel ([6fddc6b](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/6fddc6ba01cee78fd8ae7e79a1cdbfd85a0d76ad))
* **cuda:** sample linear and two-dimensional tables as GL does ([6ae5d07](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/6ae5d0772b5cad9c366f6084b6afc14bb5932491))

# [0.7.0](https://github.com/Fuse-Technical-Group/ocio-codegen/compare/v0.6.0...v0.7.0) (2026-12-15)


### Features

* **cuda:** take a live exposure as a kernel argument ([ae57f21](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/ae57f216f9eeebe7178a57543384a48418009ad3))

# [0.6.0](https://github.com/Fuse-Technical-Group/ocio-codegen/compare/v0.5.0...v0.6.0) (2026-12-14)


### Bug Fixes

* count doubled-exposure refusals under one census key ([7fa671a](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/7fa671a35722e2a2558cd5ea1efcc0955790d278))
* refuse a doubled exposure as a resolve error the CLI reports ([d14da2d](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/d14da2d312b2f9e73d08ac71c3db65922bc12687))
* take the exposure alone and refuse a transform holding its own ([c45904d](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/c45904d73510dae896fa002de58d3d3dc5c39eca))


### Features

* lead any transform with a live linear exposure ([3b8098a](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/3b8098af85b5f7f1322f2c598a0d1ff84c4ee563))

# [0.5.0](https://github.com/Fuse-Technical-Group/ocio-codegen/compare/v0.4.0...v0.5.0) (2026-12-14)


### Bug Fixes

* hold a graph against OCIO within one ulp of its input ([64968a4](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/64968a4a335a1cdaa6b35d6ceafa349595a2adc3))


### Features

* emit the ACES 2.0 appearance model and gamut compressor alone ([f9be5de](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/f9be5de24dc15848cc87cab983e4b81fd466dfab))

# [0.4.0](https://github.com/Fuse-Technical-Group/ocio-codegen/compare/v0.3.0...v0.4.0) (2026-12-14)


### Features

* emit an exponent's clamp negative style ([a55e69b](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/a55e69bceac896353a23343ddba67c11b4045e7c))
* record the target's OCIO encoding in the graph metadata ([098024d](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/098024d088616f6bcb6dc40ffeb22978b073a6ce))

# [0.3.0](https://github.com/Fuse-Technical-Group/ocio-codegen/compare/v0.2.1...v0.3.0) (2026-11-12)


### Features

* lead a display render with a live ASC CDL ([b8ff62d](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/b8ff62d966f21d05fe9ce75aa703c5cd64f450bc))

## [0.2.1](https://github.com/Fuse-Technical-Group/ocio-codegen/compare/v0.2.0...v0.2.1) (2026-11-12)


### Bug Fixes

* **cuda:** verify the kernel as a cubin, not PTX ([#29](https://github.com/Fuse-Technical-Group/ocio-codegen/issues/29)) ([7e1ee86](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/7e1ee86b6ccad3be00fd3f1a801806939e0d7100))

# [0.2.0](https://github.com/Fuse-Technical-Group/ocio-codegen/compare/v0.1.1...v0.2.0) (2026-09-21)


### Features

* rename the package to ocio_codegen ([79105ef](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/79105ef09ec805019436f1c74fcbb64c99211098))

## [0.1.1](https://github.com/Fuse-Technical-Group/ocio-codegen/compare/v0.1.0...v0.1.1) (2026-09-20)


### Bug Fixes

* **cuda:** generate every GLSL builtin form, and compile-census every transform in CI ([#17](https://github.com/Fuse-Technical-Group/ocio-codegen/issues/17)) ([283ecda](https://github.com/Fuse-Technical-Group/ocio-codegen/commit/283ecdae1c8dd2027e2fed78951b2aa70fda0fe9))
