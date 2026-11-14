# mimalloc (vendored)

- Source: https://github.com/microsoft/mimalloc, tag v3.6.1, commit 56dc5eb80145f9a3ba7ca23d47c6a248b9d8586c
  (`git clone --depth 1 --branch v3.6.1`, 2026-11-06).
- License: MIT (`LICENSE`, Copyright (c) 2018-2025 Microsoft Corporation, Daan Leijen). Kept unchanged.
- Kept: `include/`, `src/`, `LICENSE`, `readme.md`. Left out: tests, docs, IDE files, CMake files, `bin/` (prebuilt
  Windows redirect binaries), `contrib/`.
- Why (contract 08, owner 2026-11-06: "先mimalloc"; the source in the repo: "按你说的做"): the general allocator for the
  C++ value types' blocks outside the value stack. Built by tools/build.py as one translation unit (`src/static.c`, C),
  the flags of mimalloc's CMake static library: `-DMI_STATIC_LIB -DNDEBUG -ftls-model=initial-exec` (no
  `MI_MALLOC_OVERRIDE`: the process's malloc is not replaced; contract 08: no global hooks). In the asan variant also
  `-DMI_TRACK_ASAN=1` (config/sources.json `variant_flags`; its CMake option `MI_TRACK_ASAN`): mimalloc poisons freed
  blocks and unused page space for AddressSanitizer (refactor R2, 2026-11-11).
- Local changes: none.
