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
     
          config = { allowUnfree = true;
	                 #cudaSupport = true;   #Do not enable
 	   };
     };

     pythonEnv = pkgs.python313.withPackages (ps: with ps; [
         torch-bin
         setuptools
         wheel
         pybind11
         numpy
      ]);

      in { 
        devShells.${system}.default = pkgs.mkShell.override { stdenv = pkgs.gcc13Stdenv; } {
           buildInputs = with pkgs; [
               pythonEnv
               cmake
               ninja
               zlib 
               #libtorch-bin
               #libtorch-bin.dev
               gdb
               cudaPackages.cudatoolkit
               cudaPackages.cuda_cudart
            ];
     
      shellHook = ''export CMAKE_EXECUTABLE=${pkgs.cmake}/bin/cmake
                    export CC=${pkgs.gcc13Stdenv.cc}/bin/gcc
                    export CXX=${pkgs.gcc13Stdenv.cc}/bin/g++
                    export TORCH_CMAKE_DIR=$(python -c 'import torch.utils; print(torch.utils.cmake_prefix_path)')
                    export TORCH_LIB_DIR=$(python -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')
                    export LD_LIBRARY_PATH=$TORCH_LIB_DIR:$LD_LIBRARY_PATH
		    export LD_LIBRARY_PATH=/run/opengl-driver/lib:${pkgs.cudaPackages.cuda_cudart}/lib:${pkgs.libtorch-bin}/lib:$LD_LIBRARY_PATH
           echo -e "entorno de complilacion de cpp (gcc~13)" '';
   };
  };
 }

#export LD_LIBRARY_PATH="/run/opengl-driver/lib:$LD_LIBRARY_PATH"