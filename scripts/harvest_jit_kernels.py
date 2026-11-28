"""Copy kernel sources and their nvcc flags from a JIT cache into tests/jit_kernels/."""
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

corpus = Path(__file__).resolve().parent.parent / 'tests' / 'jit_kernels'


def harvest(cache_dir: Path, num_per_kernel: int) -> None:
    groups = defaultdict(list)
    for entry in sorted(cache_dir.glob('*/meta.json')):
        meta = json.loads(entry.read_text())
        name = entry.parent.name.rsplit('.', 1)[0]
        groups[meta['compiler_options']['arch'], name].append((entry.parent, meta))

    for arch in {arch for arch, _ in groups}:
        shutil.rmtree(corpus / f'sm_{arch}', ignore_errors=True)
    for (arch, name), entries in sorted(groups.items()):
        step = max(len(entries) // num_per_kernel, 1)
        for directory, meta in entries[::step][:num_per_kernel]:
            args = meta['command'].split()
            flags = [arg for i, arg in enumerate(args)
                     if i > 1 and arg != '--cubin'
                     and '--output-file' not in args[i - 1:i + 1]
                     and '--include-path' not in args[i - 1:i + 1]]
            target = corpus / f'sm_{arch}' / f'{directory.name}.cu'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f'// nvcc {" ".join(flags)}\n' + (directory / 'kernel.cu').read_text())
        print(f'sm_{arch} {name}: {min(len(entries), num_per_kernel)} of {len(entries)}')


if __name__ == '__main__':
    harvest(Path(sys.argv[1]) / 'cache', int(sys.argv[2]) if len(sys.argv) > 2 else 2)
