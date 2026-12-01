# Per-GPU Assembly-Level Kernel Slot (`Level 2`)

This directory holds optional, architecture-specific hand-written or Python-generated assembly kernels
(AMD GCN/RDNA `.s` -> `.hsaco`, NVIDIA PTX `.ptx` -> `.cubin`) that override individual hot operators
in `sbn4::factor::siqs_gpu_ops` at runtime via `sbn4::factor::siqs_gpu_bind_arch_module()`.

## Three-Level Specialization Hierarchy

| Level | Mechanism | Location | When to Use |
| :--- | :--- | :--- | :--- |
| **Level 0** | Single-source C++20 templates + `gpu::arch_profile` | `src/factor/gpu/kernels/siqs_generic.gpu.cpp` | Baseline portability across AMD RDNA/CDNA & NVIDIA Ada/Hopper/Blackwell |
| **Level 1** | Per-GPU inline assembly & compiler intrinsics | `src/gpu/prim/gcn_gfx1151.hpp`, `src/gpu/prim/ptx_sm89.hpp` | Force `ds_add_u32` (no-return), `v_mbcnt_lo`, `red.shared.add.u32`, `lop3.b32`, cache hints (`cs`/`wt`) |
| **Level 2** | External Code Object `.hsaco` / `.cubin` / `.ptx` | `src/factor/gpu/kernels/arch/<arch>/` | Explicit VGPR/register-file scheduling, dual-issue `v_dual_*` (RDNA3.5), or custom SASS/PTX scheduling |

## Supported Override Symbol Names

Any subset of the following `extern "C"` kernel symbols may be exported by a module passed in
`siqs_gpu_params::arch_module_path`; missing symbols automatically fall back to the Level 0/1 C++ kernels:

- `sbn4_k1_wave32_flat_b4` / `sbn4_k1_wave32_flat_b5`
- `sbn4_k3_sieve_block_b4` / `sbn4_k3_sieve_block_b5`
- `sbn4_k4_resieve_b4` / `sbn4_k4_resieve_b5`
- `sbn4_k_gf2_spmv`

## Building External Code Objects

### AMD Radeon 8060S (`gfx1151`, RDNA 3.5)
```bash
clang -x assembler --target=amdgcn-amd-amdhsa -mcpu=gfx1151 \
      -c src/factor/gpu/kernels/arch/gfx1151/sieve_block.s -o sieve_block.o
ld.lld -shared sieve_block.o -o sieve_block_gfx1151.hsaco
```

### NVIDIA RTX 4090 (`sm_89`, Ada Lovelace)
```bash
ptxas -arch=sm_89 -O3 --verbose \
      src/factor/gpu/kernels/arch/sm_89/sieve_block.ptx -o sieve_block_sm89.cubin
# Or load raw .ptx directly via CUDA Driver API cuModuleLoad() for JIT compilation.
```
