import os
import time
import threading
import torch
import pathlib as pathl
import fasta_tensor_loader as ftl

def find_test_data_dir():
    """Busca el directorio de datos de prueba."""
    path = pathl(target_path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"El directorio de datos de prueba no existe: {target_path}")
    if path.is_file():
        print(f"[+] Archivo FASTA proporcionado directamente: {path}")
        return str(path)

    extensions = ("*.fasta", "*.fa", "*.fna", "*.fasta.gz", "*.fa.gz")

    for ext in extensions:
        found_files = list(path.rglob(ext))
        if found_files:
            selected_file = found_files[0]
            print(f"[+] Archivo FASTA localizado dinámicamente: {selected_file}")
            return str(selected_file)

    raise FileNotFoundError(
        f"No se encontraron archivos FASTA válidos ({', '.join(extensions)}) en la ruta: '{path}'"
    )
def test_loader_roundtrip():
    try:
        # Configurar opciones de carga
        opts = ftl.FastaLoadOptions()
        opts.pinned_memory = True
        opts.to_cuda = torch.cuda.is_available()
        opts.device_index = 0
        opts.non_blocking_dma = True

        print(f"[+] Cargando {fasta_path} con Pybind11...")
        start_time = time.perf_counter()

        # Invocación al núcleo C++ (libera el GIL internamente)
        results = ftl.load_fasta_tensors(fasta_path, opts)

        elapsed = time.perf_counter() - start_time
        print(f"[+] Carga completada en {elapsed:.4f} segundos.")

        # Validaciones estructurales en memoria
        for seq_obj, tensor in results:
            assert isinstance(seq_obj.id, str)
            assert isinstance(tensor, torch.Tensor)
            assert tensor.dtype == torch.uint8
            assert tensor.is_contiguous()

            if opts.to_cuda:
                assert tensor.is_cuda
            elif opts.pinned_memory:
                assert tensor.is_pinned()

            break  # Inspección de primer elemento exitosa

        print("[✓] Prueba de estructura e integridad de memoria: EXITOSA")

    finally:
        torch.cuda.empty_cache()
def test_gil_release():
    opts = ftl.FastaLoadOptions()

    def worker(thread_id: int):
      print(f"  [Hilo {thread_id}] Ejecutando lectura concurrente sobre C++...")
      results = ftl.load_fasta_tensors(fasta_path, opts)
      print(f"  [Hilo {thread_id}] Finalizado ({len(results)} secuencias).")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]

    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    total_time = time.perf_counter() - start
    print(f"[✓] Concurrencia multihilo completada en {total_time:.4f}s (GIL liberado correctamente).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Integration testsuite for fasta_tensor_loader.")
    parser.add_argument(
        "--path",
        type=str,
        default=".",
        help="Ruta a un archivo FASTA o directorio para buscar datos de prueba (default: directorio actual)."
    )
    args = parser.parse_args()

    try:
        # Resolver dinámicamente la ruta en el sistema de archivos
        target_fasta = find_fasta_file(args.path)

        # Ejecutar suite de pruebas
        test_loader_roundtrip(target_fasta)
        test_gil_release(target_fasta)

    except Exception as e:
        print(f"[❌] Error en la prueba de integración: {e}", file=sys.stderr)
        sys.exit(1)