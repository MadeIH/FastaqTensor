from setuptools import setup, extension
from setuptools.command.build_ext import build_ext
import subprocess
import os

class CMakeExtension(Extension):
    def __init__(self, name, sourcedir=""):
        Extension.__init__(self, name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)

class CMakeBuild(build_ext):
    def build_extension(self, ext):
        
        import torch
        import pybind11

        extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))


        cmake_args = [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}",
            f"-DPYTHON_EXECUTABLE={os.sys.executable}",
            f"-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_PREFIX_PATH={torch.utils.cmake_prefix_path};{pybind11.get_cmake_dir()}"
        ]

        build_args = ["--config", "Release", "-j"]

        if not os.path.exists(self.build_temp):
            os.makedirs(self.build_temp)


        subprocess.check_call(["cmake", ext.sourcedir] + cmake_args, cwd=self.build_temp)
        subprocess.check_call(["cmake", "--build", "."] + build_args, cwd=self.build_temp)

setup(
    ext_modules=[CMakeExtension("fasta_tensor_loader")],
    cmdclass={"build_ext": CMakeBuild},
)