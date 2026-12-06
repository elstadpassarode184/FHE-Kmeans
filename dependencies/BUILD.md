# Native dependencies and application builds

The recorded host ran Ubuntu 20.04 with GNU C++ 11.4.0, CMake 3.27.7 and CUDA 12.4.131 on Intel Xeon Gold 6258R and NVIDIA GeForce RTX 3090 hardware. The GPU driver was 580.178.04. The multi-GPU build used NCCL; the archived shared-library SHA-256 is `78df2f31f6db8142ec546a1e5a31cb066f7892d12d2f665b448f8069a08ef807`.

## Dependency identity and preparation

The archived OpenFHE Chebyshev evaluator corresponds to revision `dd8d3740604473c1fb0adec3ca1a0fa5f0cf9964`. The corresponding FIDESlib evaluation unit is `src/CKKS/ApproxModEval.cu` at `fa972864ae8d624e77d3ac6ad31a1d40ef1c4d0c`. The measured system used previously patched OpenFHE and multi-GPU FIDESlib installations. The checked-in affine patch, before/after evaluation-unit hashes, three OpenFHE static library hashes and corrected FIDESlib archive hash identify the portion verified here. Rebuilding the complete historical library from a public checkout also requires the earlier local patch set and build configuration. Its redistributable form is pending author verification. [Pinned OpenFHE revision](https://github.com/openfheorg/openfhe-development/commit/dd8d3740604473c1fb0adec3ca1a0fa5f0cf9964) · [Pinned FIDESlib source](https://github.com/CAPS-UMU/FIDESlib/blob/fa972864ae8d624e77d3ac6ad31a1d40ef1c4d0c/src/CKKS/ApproxModEval.cu)

On Linux, working in a separate copy of the matching FIDESlib source tree, set `PATCH_FILE` to the absolute path of the supplied `fideslib-affine.patch`. Compare both fingerprints with [the recorded identities](identities.json).

```sh
sha256sum src/CKKS/ApproxModEval.cu
git apply --check "$PATCH_FILE"
git apply "$PATCH_FILE"
sha256sum src/CKKS/ApproxModEval.cu
```

For an available, appropriately patched OpenFHE source tree, configure and install the Release build with static libraries and GNU C++ 11. Use that installation for the FIDESlib build. Set the following environment variables to local source and installation directories before running the commands. The local CUDA and NCCL development files must be visible to CMake. The recorded FIDESlib cache used static output, architecture 86, and disabled tests, benchmarks and its bundled OpenFHE installation.

```sh
cmake -S "$OPENFHE_SRC" -B build-openfhe -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++-11 -DBUILD_STATIC=ON -DCMAKE_INSTALL_PREFIX="$OPENFHE_PREFIX"
cmake --build build-openfhe --parallel
cmake --install build-openfhe

cmake -S "$FIDES_SRC" -B build-fides -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++-11 -DBUILD_STATIC=ON -DFIDESLIB_ARCH=86 \
  -DFIDESLIB_INSTALL_OPENFHE=OFF -DFIDESLIB_COMPILE_TESTS=OFF -DFIDESLIB_COMPILE_BENCHMARKS=OFF \
  -DOPENFHE_INSTALL_PREFIX="$OPENFHE_PREFIX" -DOpenFHE_DIR="$OPENFHE_PREFIX/lib/OpenFHE" \
  -DFIDESLIB_INSTALL_PREFIX="$FIDES_PREFIX" -DCMAKE_INSTALL_PREFIX="$FIDES_PREFIX"
cmake --build build-fides --parallel
cmake --install build-fides
```

These commands document the configuration for a compatible source tree. Reproducing the archived binaries in a clean native build remains to be verified. The affine patch was applied locally to the pinned upstream source with LF line endings. The resulting file matched the archived corrected SHA-256.

## Applications and inputs

Use the repository root as the working directory. Choose the variant listed under `application_source` in the run’s `launch.json`. The backend variant is used for Tables 9–10, storage for Tables 11–12, normalization for Tables 13–14, three_paths for Table 15, and capacity for Table 16 and the paper-side Table 18 instance. Table 17 uses the separate plaintext records. The public source omits a private dataset option and its device estimates from the archived drivers. The historical executable hashes in `identities.json` identify the measured builds.

```sh
variant=three_paths
src="application/$variant/gpu"
builddir=build
if [ "$variant" = storage ]; then builddir=build_gcc11; fi
cmake -S "$src" -B "$src/$builddir" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++-11 -DPROJECT_FIDESLIB_PREFIX="$FIDES_PREFIX" \
  -DFIDES_OPENFHE_PREFIX="$OPENFHE_PREFIX" -DCUDAToolkit_ROOT="$CUDA_ROOT"
cmake --build "$src/$builddir" --parallel
```

The compiled default data directory is `application/<variant>/data/`. Place the prepared inputs there, or point that directory at the prepared `data/` in a clean working copy. For a record with an explicit `--data-path`, resolve its path relative to the repository root. The recorded CPU affinities and GPU identifiers describe the measurement host. Map them to the intended physical devices before executing on other hardware. Application and parent-process elapsed times have distinct boundaries. The standard-library checks in the README use only saved observations.
