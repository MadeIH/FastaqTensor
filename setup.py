import os
import shlex
import shutil
import subprocess
import sys
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _collect_cmake_prefix_paths():
    import pybind11
    import torch

    env_prefix = os.environ.get("CMAKE_PREFIX_PATH", "")
    env_paths = filter(None, env_prefix.replace(";", os.pathsep).split(os.pathsep))
    pkg_paths = filter(
        os.path.exists,
        filter(None, (torch.utils.cmake_prefix_path, pybind11.get_cmake_dir())),
    )
    return list(dict.fromkeys([*env_paths, *pkg_paths]))


def _cmake_configure_args(extdir, build_type):
    cmake_args = [
        f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}",
        f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_{build_type.upper()}={extdir}",
        f"-DPython3_EXECUTABLE={sys.executable}",
        f"-DCMAKE_BUILD_TYPE={build_type}",
        f"-DCMAKE_PREFIX_PATH={';'.join(_collect_cmake_prefix_paths())}",
        "-DFASTA_BUILD_CLI=OFF",
        "-DFASTA_BUILD_TESTS=OFF",
    ]

    torch_dir = os.environ.get("Torch_DIR")
    if torch_dir:
        cmake_args.append(f"-DTorch_DIR={torch_dir}")

    extra_cmake_args = os.environ.get("CMAKE_ARGS", "")
    if extra_cmake_args:
        cmake_args.extend(shlex.split(extra_cmake_args))

    if shutil.which("ninja"):
        cmake_args.extend(["-G", "Ninja"])

    return cmake_args


def _cmake_build_args(target_name, build_type):
    jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or str(os.cpu_count() or 1)
    return [
        "--config",
        build_type,
        "--target",
        target_name,
        "--parallel",
        jobs,
    ]


class CMakeExtension(Extension):
    def __init__(self, name, sourcedir=""):
        super().__init__(name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)


class CMakeBuild(build_ext):
    def build_extension(self, ext):
        extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
        build_type = os.environ.get("CMAKE_BUILD_TYPE", "Release")

        cmake_args = _cmake_configure_args(extdir, build_type)
        build_args = _cmake_build_args(ext.name, build_type)

        os.makedirs(self.build_temp, exist_ok=True)
        subprocess.check_call(["cmake", ext.sourcedir] + cmake_args, cwd=self.build_temp)
        subprocess.check_call(["cmake", "--build", "."] + build_args, cwd=self.build_temp)


setup(
    ext_modules=[CMakeExtension("fasta_tensor_loader")],
    cmdclass={"build_ext": CMakeBuild},
)
