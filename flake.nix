{
  description = "FASTA/FASTQ to PyTorch tensor loader";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config = {
          allowUnfree = true;
          cudaSupport = false;
        };
      };

      pythonEnv = pkgs.python313.withPackages (ps: with ps; [
        torch-bin
        setuptools
        wheel
        pybind11
        pytest
        numpy
      ]);

      cpuTorch = pkgs.python313Packages.torch;

      cpuPythonEnv = pkgs.python313.withPackages (ps: with ps; [
        torch
        setuptools
        wheel
        pybind11
        pytest
        numpy
      ]);

      cudaPackagesList = with pkgs.cudaPackages; [
        cuda_nvcc
        cuda_cudart
        libcublas
        cuda_cccl
        cuda_nvrtc
        cuda_nvtx
        libcurand
        libcufft
        libcusparse
        libcusolver
      ];

      cudaEnv = pkgs.symlinkJoin {
        name = "cuda-toolkit-merged";
        paths = pkgs.lib.concatMap
          (p: map (output: p.${output}) (p.outputs or [ "out" ]))
          cudaPackagesList;
      };

      commonBuildInputs = with pkgs; [
        pythonEnv
        cmake
        ninja
        zlib
        gdb
      ];

      commonShellHook = ''
        export CC="${pkgs.gcc13Stdenv.cc}/bin/gcc"
        export CXX="${pkgs.gcc13Stdenv.cc}/bin/g++"
        export Python3_ROOT_DIR="${pythonEnv}"
        export TORCH_CMAKE_DIR="$(${pythonEnv}/bin/python -c 'import torch.utils; print(torch.utils.cmake_prefix_path)')"
        export Torch_DIR="$TORCH_CMAKE_DIR/Torch"
        export TORCH_LIB_DIR="$(${pythonEnv}/bin/python -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"
        export PYBIND11_CMAKE_DIR="$(${pythonEnv}/bin/python -c 'import pybind11; print(pybind11.get_cmake_dir())')"
        export pybind11_DIR="$PYBIND11_CMAKE_DIR"
        export LD_LIBRARY_PATH="$TORCH_LIB_DIR''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        export CMAKE_PREFIX_PATH="$TORCH_CMAKE_DIR:$PYBIND11_CMAKE_DIR''${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
      '';
    in
    {
      devShells.${system} = {
        # Default stdenv matches the binary-cached CPU torch's libstdc++.
        cpu = pkgs.mkShell {
          # Keep $PWD/outputs/out/lib out of the RUNPATH of everything built here.
          NIX_NO_SELF_RPATH = 1;

          buildInputs = with pkgs; [
            cpuPythonEnv
            cpuTorch.dev
            cpuTorch.cxxdev
            cmake
            ninja
            zlib
            gdb
          ];

          shellHook = ''
            export CC="${pkgs.stdenv.cc}/bin/gcc"
            export CXX="${pkgs.stdenv.cc}/bin/g++"
            export Python3_ROOT_DIR="${cpuPythonEnv}"
            export TORCH_CMAKE_DIR="${cpuTorch.dev}/share/cmake"
            export Torch_DIR="$TORCH_CMAKE_DIR/Torch"
            export TORCH_LIB_DIR="${cpuTorch.lib}/lib"
            export PYBIND11_CMAKE_DIR="$(${cpuPythonEnv}/bin/python -c 'import pybind11; print(pybind11.get_cmake_dir())')"
            export pybind11_DIR="$PYBIND11_CMAKE_DIR"
            export CMAKE_PREFIX_PATH="$TORCH_CMAKE_DIR:$PYBIND11_CMAKE_DIR''${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
            export LD_LIBRARY_PATH="$TORCH_LIB_DIR:${pkgs.stdenv.cc.cc.lib}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            echo "[fasta_tensor_loader] CPU devShell active (GCC ${pkgs.stdenv.cc.version} + CPU LibTorch)"
          '';
        };

        gpu = pkgs.mkShell.override { stdenv = pkgs.gcc13Stdenv; } {
          # Keep $PWD/outputs/out/lib out of the RUNPATH of everything built here.
          NIX_NO_SELF_RPATH = 1;

          buildInputs = commonBuildInputs ++ [ cudaEnv ] ++ cudaPackagesList;

          shellHook = ''
            ${commonShellHook}
            export CUDA_HOME="${cudaEnv}"
            export CUDA_PATH="${cudaEnv}"
            export CUDAToolkit_ROOT="${cudaEnv}"
            export CUDAHOSTCXX="$CXX"
            export CMAKE_PREFIX_PATH="${cudaEnv}''${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
            NVIDIA_HOST_DIR="$PWD/.nix-nvidia-libs"
            mkdir -p "$NVIDIA_HOST_DIR"
            rm -f "$NVIDIA_HOST_DIR"/lib*.so*
            for dir in /usr/lib64 /usr/lib/x86_64-linux-gnu; do
              if [ -d "$dir" ]; then
                for lib in \
                    "$dir"/libcuda.so* \
                    "$dir"/libnvidia-ml.so* \
                    "$dir"/libnvidia-ptxjitcompiler.so* \
                    "$dir"/libnvidia-fatbinaryloader.so*; do
                  [ -e "$lib" ] && ln -sf "$lib" "$NVIDIA_HOST_DIR/"
                done
              fi
            done
            export LD_LIBRARY_PATH="${pkgs.stdenv.cc.cc.lib}/lib:/run/opengl-driver/lib:$NVIDIA_HOST_DIR:${cudaEnv}/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            echo "[fasta_tensor_loader] GPU/CUDA devShell active (GCC 13 + CUDA + LibTorch)"
          '';
        };

        default = self.devShells.${system}.cpu;
      };
    };
}
