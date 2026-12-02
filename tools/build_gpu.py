#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Dual-backend GPU builder for libsbn v4 (AMD ROCm HIP / NVIDIA CUDA).

Usage:
  python3 -B tools/build_gpu.py lib   [--backend auto|hip|cuda] [--arch auto|gfx1151|sm_89] [--locks-held]
  python3 -B tools/build_gpu.py check [--backend auto|hip|cuda] [--arch auto|gfx1151|sm_89] [--only NAME] [--locks-held]
  python3 -B tools/build_gpu.py disasm [--backend auto|hip|cuda] [--arch auto|gfx1151|sm_89] [--locks-held]

Pure-CPU build/native/libsbn4.a stays 100% isolated (zero GPU dependencies, zero heap/TLS regressions).
GPU objects archive into build/gpu-<backend>/libsbn4_gpu.a and link against build/native/libsbn4.a.
"""
import argparse
import fcntl
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def take_locks(paths, timeout):
    held = []
    for p in paths:
        if not Path(p).parent.is_dir():
            continue
        f = open(p, 'a')
        start = time.monotonic()
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f'waiting for {p} (a timing run or another build holds it)', flush=True)
            while True:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() - start > timeout:
                        raise SystemExit(f'lock timeout after {timeout} s: {p}')
                    time.sleep(1)
        held.append(f)
    return held


def detect_backend(requested):
    if requested != 'auto':
        return requested
    has_nvcc = shutil.which('nvcc') is not None
    has_hipcc = shutil.which('hipcc') is not None
    if has_nvcc and os.path.exists('/dev/nvidia0'):
        return 'cuda'
    if has_hipcc and (os.path.exists('/dev/kfd') or os.path.exists('/dev/dri/renderD128')):
        return 'hip'
    if has_nvcc:
        return 'cuda'
    if has_hipcc:
        return 'hip'
    raise SystemExit('Neither hipcc (ROCm) nor nvcc (CUDA) found in PATH')


def detect_arch(backend, requested):
    if requested != 'auto':
        return requested
    if backend == 'hip':
        agent_enum = shutil.which('rocm_agent_enumerator')
        if agent_enum:
            out = subprocess.check_output([agent_enum], text=True).splitlines()
            for line in out:
                s = line.strip()
                if s.startswith('gfx') and s != 'gfx000':
                    return s
        return 'gfx1151'
    if backend == 'cuda':
        nvsmi = shutil.which('nvidia-smi')
        if nvsmi:
            try:
                cc = subprocess.check_output(
                    [nvsmi, '--query-gpu=compute_cap', '--format=csv,noheader'], text=True
                ).splitlines()[0].strip()
                if '.' in cc:
                    maj, mn = cc.split('.', 1)
                    return f'sm_{maj}{mn}'
            except Exception:
                pass
        return 'sm_89'
    raise SystemExit(f'Unsupported backend: {backend}')


class GpuBuilder:
    def __init__(self, backend, arch):
        self.backend = backend
        self.arch = arch
        self.tc = json.loads((ROOT / 'config/toolchain.json').read_text())
        self.manifest = json.loads((ROOT / 'config/gpu_sources.json').read_text())
        self.out = ROOT / 'build' / f'gpu-{backend}'
        self.out.mkdir(parents=True, exist_ok=True)
        self.cxx = self.tc['toolchain']['cxx']
        self.ar = self.tc['toolchain']['ar']
        self.host_flags = (
            list(self.tc['common_flags'])
            + list(self.tc['groups']['native']['flags'])
            + list(self.tc['cxx_flags'])
        )
        self.link_libs = ['-lamdhip64', '-lpthread'] if backend == 'hip' else ['-lcudart', '-lcuda', '-lpthread']
        if backend == 'cuda':
            # Locate CUDA lib64 alongside nvcc so clang++ finds -lcudart cleanly
            nvcc_path = Path(shutil.which('nvcc')).resolve()
            cuda_lib64 = nvcc_path.parent.parent / 'lib64'
            if cuda_lib64.is_dir():
                self.link_libs = [f'-L{cuda_lib64}', f'-Wl,-rpath,{cuda_lib64}', *self.link_libs]
            # WSL2 CUDA driver stub/libcuda.so location
            wsl_lib = Path('/usr/lib/wsl/lib')
            if wsl_lib.is_dir():
                self.link_libs = [f'-L{wsl_lib}', f'-Wl,-rpath,{wsl_lib}', *self.link_libs]
        else:
            rocm_lib = Path('/opt/rocm/lib')
            if rocm_lib.is_dir():
                self.link_libs = [f'-L{rocm_lib}', f'-Wl,-rpath,{rocm_lib}', *self.link_libs]

    def gpu_compile_cmd(self, src, obj):
        if self.backend == 'hip':
            return [
                'hipcc', '-x', 'hip', '-O3', '-g', '-std=c++20',
                f'--offload-arch={self.arch}',
                '-fno-exceptions', '-fno-rtti',
                '-Wall', '-Wextra',
                '-Isrc', '-c', src, '-o', str(obj),
            ]
        return [
            'nvcc', '-x', 'cu', '-O3', '-lineinfo', '-std=c++20',
            f'-arch={self.arch}',
            '-Xcompiler', '-fno-exceptions,-fno-rtti,-fPIC',
            '-Isrc', '-c', src, '-o', str(obj),
        ]

    def compile_one(self, src, kind, prefix=''):
        obj = self.out / 'obj' / prefix / (src + '.o')
        obj.parent.mkdir(parents=True, exist_ok=True)
        rec = Path(str(obj) + '.json')
        dep = Path(str(obj) + '.d')
        if kind == 'gpu':
            cmd = self.gpu_compile_cmd(src, obj)
            if self.backend == 'hip':
                dep.unlink(missing_ok=True)
                cmd_run = [*cmd, '-MD', '-MF', str(dep)]
            else:
                cmd_run = cmd
        else:
            dep.unlink(missing_ok=True)
            cmd = [self.cxx, *self.host_flags, '-c', src, '-o', str(obj)]
            cmd_run = [*cmd, '-MD', '-MF', str(dep)]

        old = json.loads(rec.read_text()) if rec.exists() else {}
        fresh = (
            obj.exists()
            and old.get('command') == cmd
            and old.get('object_sha256') == sha256(obj)
            and old.get('dependencies')
            and all((ROOT / p if not Path(p).is_absolute() else Path(p)).is_file()
                    and sha256(ROOT / p if not Path(p).is_absolute() else Path(p)) == h
                    for p, h in old['dependencies'].items())
        )
        if not fresh:
            print(shlex.join(cmd), flush=True)
            if subprocess.run(cmd_run, cwd=ROOT).returncode != 0:
                raise SystemExit(f'compile failed: {src}')
            deps = [src]
            if dep.exists():
                body = dep.read_text().replace('\\\n', ' ').split(':', 1)[1]
                deps = [p for p in body.split() if (ROOT / p if not Path(p).is_absolute() else Path(p)).is_file()]
            else:
                # For nvcc without -MF, track direct headers under src/gpu and src/factor/gpu
                for d in ('src/gpu', 'src/factor/gpu'):
                    for p in sorted((ROOT / d).rglob('*.hpp')):
                        deps.append(str(p.relative_to(ROOT)))
            dep_map = {}
            for p in sorted(set(deps)):
                full = ROOT / p if not Path(p).is_absolute() else Path(p)
                if full.is_file():
                    dep_map[p] = sha256(full)
            rec.write_text(json.dumps({
                'command': cmd,
                'object_sha256': sha256(obj),
                'dependencies': dep_map,
            }, indent=2))
        return obj

    def ensure_cpu_lib(self):
        cpu_lib = ROOT / 'build' / 'native' / 'libsbn4.a'
        if not cpu_lib.exists():
            print('building pure-CPU build/native/libsbn4.a first...', flush=True)
            rc = subprocess.run([sys.executable, '-B', 'tools/build.py', 'lib', '--variant', 'native', '--locks-held'],
                                cwd=ROOT).returncode
            if rc != 0:
                raise SystemExit('pure-CPU libsbn4.a build failed')
        return cpu_lib

    def build_lib(self):
        objs = [self.compile_one(e['path'], e['kind']) for e in self.manifest['gpu_sources']]
        archive = self.out / 'libsbn4_gpu.a'
        archive.unlink(missing_ok=True)
        cmd = [self.ar, 'rcs', str(archive), *(str(o) for o in objs)]
        print(shlex.join(cmd), flush=True)
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            raise SystemExit('archive failed')
        return archive, objs

    def link_exe(self, obj, exe, gpu_lib, cpu_lib):
        if self.backend == 'hip':
            # Link via hipcc so AMD offload fatbin registration constructors are included properly
            cmd = ['hipcc', f'--offload-arch={self.arch}', str(obj), str(gpu_lib), str(cpu_lib),
                   *self.link_libs, '-o', str(exe)]
        else:
            # Link device code via nvcc dlink or clang++ + cudart; nvcc handles CUDA fatbin registration seamlessly
            cmd = [self.cxx, str(obj), str(gpu_lib), str(cpu_lib), *self.link_libs, '-o', str(exe)]
        print(shlex.join(cmd), flush=True)
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            raise SystemExit(f'link failed: {exe}')

    def run_check(self, only):
        cpu_lib = self.ensure_cpu_lib()
        gpu_lib, _ = self.build_lib()
        gates = self.manifest['gates']
        if only:
            gates = [g for g in gates if g['name'] in only]
            if not gates:
                raise SystemExit(f'no matching GPU gate in {only}')
        for g in gates:
            obj = self.compile_one(g['path'], 'host', prefix='tests')
            exe = self.out / 'tests' / g['name']
            exe.parent.mkdir(parents=True, exist_ok=True)
            self.link_exe(obj, exe, gpu_lib, cpu_lib)
            t0 = time.monotonic()
            r = subprocess.run([str(exe)], cwd=ROOT, timeout=g.get('timeout_s', 30))
            dt = time.monotonic() - t0
            if r.returncode != 0:
                raise SystemExit(f'GPU gate failed ({r.returncode}): {g["name"]}')
            print(f'PASS {g["name"]} ({dt:.2f} s) [{self.backend}/{self.arch}]', flush=True)

    def run_bench(self, extra_args, bench_target='siqs'):
        cpu_lib = self.ensure_cpu_lib()
        gpu_lib, _ = self.build_lib()
        if bench_target == 'gf2':
            bench_src = 'bench/gpu/gf2_gpu_bench.cpp'
            exe_name = 'gf2_gpu_bench'
        elif bench_target == 'gnfs':
            bench_src = 'bench/gpu/gnfs_gpu_bench.cpp'
            exe_name = 'gnfs_gpu_bench'
        else:
            bench_src = 'bench/gpu/siqs_gpu_bench.cpp'
            exe_name = 'siqs_gpu_bench'
        obj = self.compile_one(bench_src, 'host', prefix='bench')
        exe = self.out / 'bench' / exe_name
        exe.parent.mkdir(parents=True, exist_ok=True)
        self.link_exe(obj, exe, gpu_lib, cpu_lib)
        try:
            rc = subprocess.run([str(exe), *extra_args], cwd=ROOT).returncode
            if rc != 0:
                raise SystemExit(f'GPU bench failed ({rc})')
        finally:
            exe.unlink(missing_ok=True)

    def run_disasm(self):
        _, objs = self.build_lib()
        kernel_entries = [
            (e['path'], next(o for o in objs if e['path'] in str(o)))
            for e in self.manifest['gpu_sources']
            if e['kind'] == 'gpu' and '/kernels/' in e['path']
        ]
        if self.backend == 'hip':
            objdump = (shutil.which('llvm-objdump') or shutil.which('llvm-objdump-21')
                       or '/usr/lib/llvm-21/bin/llvm-objdump')
            bundler = (shutil.which('clang-offload-bundler') or shutil.which('clang-offload-bundler-21')
                       or '/usr/lib/llvm-21/bin/clang-offload-bundler')
            for src_path, target in kernel_entries:
                stem = Path(src_path).stem.replace('.', '_')
                hsaco = self.out / f'{stem}_{self.arch}.hsaco'
                co = self.out / f'{stem}_{self.arch}.co'
                try:
                    subprocess.run([
                        'hipcc', '--genco', '-x', 'hip', '-O3', '-std=c++20',
                        f'--offload-arch={self.arch}', '-fno-exceptions', '-fno-rtti',
                        '-Isrc', src_path, '-o', str(hsaco)
                    ], cwd=ROOT, check=True)
                    subprocess.run([
                        bundler, '-unbundle', '-type=o',
                        f'-targets=hipv4-amdgcn-amd-amdhsa--{self.arch}',
                        f'-input={hsaco}', f'-output={co}'
                    ], check=True)
                    out = subprocess.check_output([objdump, '-d', f'--mcpu={self.arch}', str(co)], text=True)
                    ds_add = sum(1 for ln in out.splitlines() if 'ds_add_u32' in ln)
                    ds_add_rtn = sum(1 for ln in out.splitlines() if 'ds_add_rtn_u32' in ln)
                    mbcnt = sum(1 for ln in out.splitlines() if 'v_mbcnt_lo' in ln)
                    nt_loads = sum(1 for ln in out.splitlines() if 'global_load_b32' in ln and ('nt' in ln or 'slc' in ln))
                    b128_loads = sum(1 for ln in out.splitlines() if 'global_load_b128' in ln)
                    scratch_spills = sum(1 for ln in out.splitlines() if 'scratch_load' in ln or 'scratch_store' in ln)
                    print(f'[{self.backend}/{self.arch}] ISA check on {target.name}:')
                    print(f'  ds_add_u32 (no-return LDS atomic): {ds_add}')
                    print(f'  ds_add_rtn_u32 (return-value LDS atomic): {ds_add_rtn}')
                    print(f'  v_mbcnt_lo (Wave32 prefix rank): {mbcnt}')
                    print(f'  global_load_b128 (128-bit vector loads): {b128_loads}')
                    print(f'  non-temporal global_load_b32: {nt_loads}')
                    print(f'  scratch_load/store (VGPR spills): {scratch_spills}')
                finally:
                    hsaco.unlink(missing_ok=True)
                    co.unlink(missing_ok=True)
        else:
            cuobjdump = shutil.which('cuobjdump')
            if not cuobjdump:
                raise SystemExit('cuobjdump not found in PATH')
            for _, target in kernel_entries:
                out = subprocess.check_output([cuobjdump, '--dump-sass', str(target)], text=True)
                red_s = sum(1 for ln in out.splitlines() if 'ATOMS.ADD' in ln or 'RED' in ln or 'STS' in ln)
                red_pure = sum(1 for ln in out.splitlines() if 'RED.' in ln or 'ATOMS.POPC' in ln or 'ATOMS.ADD' in ln)
                lop3 = sum(1 for ln in out.splitlines() if 'LOP3' in ln)
                popc = sum(1 for ln in out.splitlines() if 'POPC' in ln)
                ldg128 = sum(1 for ln in out.splitlines() if 'LDG.E.128' in ln)
                local_spills = sum(1 for ln in out.splitlines() if 'LDL' in ln or 'STL' in ln)
                print(f'[{self.backend}/{self.arch}] SASS check on {target.name}:')
                print(f'  shared atomic/red instructions: {red_pure} (total shared store/red: {red_s})')
                print(f'  LOP3 instructions: {lop3}')
                print(f'  POPC instructions: {popc}')
                print(f'  LDG.E.128 instructions: {ldg128}')
                print(f'  LDL/STL (register spills): {local_spills}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=('lib', 'check', 'bench', 'disasm'))
    ap.add_argument('--backend', choices=('auto', 'hip', 'cuda'), default='auto')
    ap.add_argument('--arch', default='auto')
    ap.add_argument('--target', choices=('siqs', 'gf2', 'gnfs'), default='siqs')
    ap.add_argument('--only', action='append', default=[])
    ap.add_argument('--locks-held', action='store_true')
    ap.add_argument('--lock-timeout', type=int, default=600)
    args, rest = ap.parse_known_args()
    if rest and rest[0] == '--':
        rest = rest[1:]

    tc = json.loads((ROOT / 'config/toolchain.json').read_text())
    locks = [] if args.locks_held else take_locks(tc['locks']['order'], args.lock_timeout)
    try:
        backend = detect_backend(args.backend)
        arch = detect_arch(backend, args.arch)
        b = GpuBuilder(backend, arch)
        if args.action == 'lib':
            b.ensure_cpu_lib()
            b.build_lib()
        elif args.action == 'check':
            b.run_check(args.only)
        elif args.action == 'bench':
            b.run_bench(rest, bench_target=args.target)
        elif args.action == 'disasm':
            b.run_disasm()
    finally:
        for f in locks:
            f.close()


if __name__ == '__main__':
    main()
