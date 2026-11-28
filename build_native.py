"""Build the optional original C++17 backend; never downloads third-party code.

Compilation happens beside the destination, then os.replace installs the new
inode atomically. A loaded .so is never truncated; failed builds preserve it.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile


def _atomic_json(path, value):
    fd, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(json.dumps(value, indent=2)+'\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def build(output=None):
    root = Path(__file__).resolve().parent
    target = Path(output).resolve() if output else root / '_native_search.so'
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    source_sha = digest(root/'native_search.cpp')
    header_sha = digest(root/'native_search.h')
    flags = ['-O3', '-std=c++17', '-shared', '-fPIC', '-fno-fast-math', '-Wall', '-Wextra']
    fd, temporary = tempfile.mkstemp(prefix=target.name+'.', suffix='.tmp', dir=target.parent)
    os.close(fd)
    command = ['g++', *flags,
               '-DSNAKE_SOURCE_SHA256="'+source_sha+'"',
               '-DSNAKE_HEADER_SHA256="'+header_sha+'"',
               str(root/'native_search.cpp'), '-o', temporary]
    try:
        compiler = subprocess.check_output(['g++', '--version'], text=True).splitlines()[0]
        subprocess.run(command, check=True)
        if digest(root/'native_search.cpp') != source_sha or digest(root/'native_search.h') != header_sha:
            raise RuntimeError('Native sources changed during build; binary not installed')
        binary_sha = digest(temporary)
        os.chmod(temporary, 0o755)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    metadata = {'compiler': compiler, 'command': command, 'flags': flags,
                'platform': platform.platform(), 'python': sys.version,
                'source_sha256': source_sha, 'header_sha256': header_sha,
                'builder_sha256': digest(Path(__file__).resolve()),
                'binary_sha256': binary_sha, 'binary': target.name,
                'abi_version': 1, 'atomic_install': True}
    _atomic_json(root/'native_build.json', metadata)
    return metadata

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output')
    print(json.dumps(build(parser.parse_args().output), indent=2))
