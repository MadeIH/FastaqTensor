{
  description = "Tensor from fasta with pytorch";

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
        export CC=${pkgs.gcc13Stdenv.cc}/bin/gcc
        export CXX=${pkgs.gcc13Stdenv.cc}/bin/g++
        export TORCH_CMAKE_DIR=$(${pythonEnv}/bin/python -c 'import torch.utils; print(torch.utils.cmake_prefix_path)')
        export Torch_DIR="$TORCH_CMAKE_DIR/Torch"
        export TORCH_LIB_DIR=$(python -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')
        export PYBIND11_CMAKE_DIR=$(python -c 'import pybind11; print(pybind11.get_cmake_dir())')
        export pybind11_DIR="$PYBIND11_CMAKE_DIR"
        export LD_LIBRARY_PATH=$TORCH_LIB_DIR:$LD_LIBRARY_PATH
        export CMAKE_PREFIX_PATH="$TORCH_CMAKE_DIR:$PYBIND11_CMAKE_DIR:$CMAKE_PREFIX_PATH"
        echo -e "entorno de complilacion de cpp (gcc~13)"
      '';
    in
    {
      devShells.${system} = {

        # CPU env
        # Uso: nix develop .#cpu

        cpu = pkgs.mkShell.override { stdenv = pkgs.gcc13Stdenv; } {
          buildInputs = commonBuildInputs;

          shellHook = ''
            ${commonShellHook}
            export LD_LIBRARY_PATH="${pkgs.stdenv.cc.cc.lib}/lib:$TORCH_LIB_DIR:$LD_LIBRARY_PATH"
            export LD_LIBRARY_PATH="$TORCH_LIB_DIR:$LD_LIBRARY_PATH"
            export CUDA_VISIBLE_DEVICES=""
            echo "[fasta_tensor_loader] Entorno CPU activo (GCC 13 + LibTorch via torch-bin)"
          '';
        };

        # 2. Entorno con aceleración GPU (Workstation NVIDIA + CUDA)
        # Uso: nix develop .#gpu (o simplemente `nix develop`)

        gpu = pkgs.mkShell.override { stdenv = pkgs.gcc13Stdenv; } {
          buildInputs = commonBuildInputs ++ [ cudaEnv ] ++ cudaPackagesList;

          shellHook = ''
            ${commonShellHook}
            export CUDA_HOME="${cudaEnv}"
            export CUDA_PATH="${cudaEnv}"
            export CUDAToolkit_ROOT="${cudaEnv}"
            export CUDAHOSTCXX="$CXX"
            export CMAKE_PREFIX_PATH="${cudaEnv}:$CMAKE_PREFIX_PATH"
            NVIDIA_HOST_DIR="$PWD/.nix-nvidia-libs"
            mkdir -p "$NVIDIA_HOST_DIR"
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
            export LD_LIBRARY_PATH="${pkgs.stdenv.cc.cc.lib}/lib:/run/opengl-driver/lib:$NVIDIA_HOST_DIR:${cudaEnv}/lib:$TORCH_LIB_DIR:$LD_LIBRARY_PATH"
            echo "[fasta_tensor_loader] Entorno GPU/CUDA activo (GCC 13 + CUDA + LibTorch)"
          '';
        };

        # default profile
        default = self.devShells.${system}.gpu;
      };
    };
}
