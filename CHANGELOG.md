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
