import torch
import monai
from monai.transforms import RandGaussianNoise

def probar_pipeline_gpu():
    print(f"--- Prueba de Flujo de Datos (MONAI v{monai.__version__}) ---")
    
    # 1. Inicialización en el Host (RAM de la CPU)
    print("1. Creando tensor de prueba [Batch, Canal, Alto, Ancho] en la RAM...")
    # Simulamos una imagen médica de 1 canal de 256x256
    tensor_cpu = torch.ones((1, 1, 256, 256)) 
    print(f"   Ubicación inicial: {tensor_cpu.device}")
    
    # 2. Transferencia a través del bus PCIe
    print("\n2. Transfiriendo tensor a la memoria VRAM de la TITAN RTX...")
    tensor_gpu = tensor_cpu.to('cuda')
    print(f"   Nueva ubicación: {tensor_gpu.device}")
    
    # 3. Operación en el Device (Cálculo en la GPU)
    print("\n3. Aplicando transformación espacial de MONAI directamente en la VRAM...")
    # Añadimos ruido gaussiano para forzar a los núcleos CUDA a trabajar
    transformacion = RandGaussianNoise(prob=1.0)
    
    # Esta operación ocurre íntegramente dentro de la TITAN RTX
    tensor_transformado = transformacion(tensor_gpu) 
    
    print(f"   ¿Sigue en la GPU tras la transformación?: {tensor_transformado.is_cuda}")
    print("\n¡Pipeline de datos y GPU validado con éxito!")

if __name__ == "__main__":
    probar_pipeline_gpu()