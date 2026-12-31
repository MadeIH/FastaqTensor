import os
import shutil
import subprocess
import sys
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class CMakeExtension(Extension):
    def __init__(self, name, sourcedir=""):
        super().__init__(name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)


class CMakeBuild(build_ext):
    def build_extension(self, ext):
        import pybind11
        import torch

        extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
        build_type = os.environ.get("CMAKE_BUILD_TYPE", "Release")

        cmake_args = [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}",
            f"-DPython3_EXECUTABLE={sys.executable}",
            f"-DCMAKE_BUILD_TYPE={build_type}",
            f"-DCMAKE_PREFIX_PATH={torch.utils.cmake_prefix_path};{pybind11.get_cmake_dir()}",
            "-DFASTA_BUILD_CLI=OFF",
            "-DFASTA_BUILD_TESTS=OFF",
        ]

        if shutil.which("ninja"):
            cmake_args.extend(["-G", "Ninja"])

        build_args = [
            "--config",
            build_type,
            "--target",
            ext.name,
            "-j",
        ]

        os.makedirs(self.build_temp, exist_ok=True)

        subprocess.check_call(
            ["cmake", ext.sourcedir] + cmake_args,
            cwd=self.build_temp,
        )
        subprocess.check_call(
            ["cmake", "--build", "."] + build_args,
            cwd=self.build_temp,
        )


setup(
    ext_modules=[CMakeExtension("fasta_tensor_loader")],
    cmdclass={"build_ext": CMakeBuild},
)
