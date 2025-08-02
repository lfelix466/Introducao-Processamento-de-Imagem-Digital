import numpy as np
from skimage.io import imread, imsave
from skimage.color import rgb2gray
from skimage.transform import rotate
from skimage.filters import threshold_otsu
import os

# Calcula o perfil de projeção horizontal de uma imagem binária.
def horizontal_projection_profile(img):
    return np.sum(img == 0, axis=1)

# Função objetivo usada para avaliar quão "alinhada" está a imagem.
def objective_function(profile):
    diffs = np.diff(profile)
    return np.sum(diffs**2)

# Rotaciona a imagem para um determinado ângulo.
def rotate_image(img, angle):
    if img.dtype != np.float64:
        img = img.astype(np.float64) / 255.0
    return rotate(img, angle, resize=True, mode='constant', cval=1.0, preserve_range=True)

# Estima o ângulo de inclinação (skew) da imagem testando diferentes ângulos.
def estimate_skew_angle(image, angle_range=np.arange(-60, 60, 0.5)):
    best_score = -np.inf
    best_angle = 0
    for angle in angle_range:
        rotated = rotate_image(image, angle)
        profile = horizontal_projection_profile(rotated)
        score = objective_function(profile)
        if score > best_score:
            best_score = score
            best_angle = angle
    return best_angle

# Função principal que aplica a correção de inclinação (deskew) na imagem.
def deskew_image(image):
    if image.shape[-1] == 4:
        image = image[:, :, :3]  # Remove o canal alfa se existir
    gray = rgb2gray(image)
    thresh = threshold_otsu(gray)
    binary = (gray < thresh).astype(np.uint8)  # Inverte: objetos escuros = 1
    angle = estimate_skew_angle(binary)
    corrected = rotate_image(image, angle)
    return corrected, angle

# Lista de imagens a processar
image_paths = [
    "neg_4.png",
    "neg_28.png",
    "partitura.png",
    "pos_24.png",
    "pos_41.png",
    "sample1.png",
    "sample2.png"
]

# Cria pasta de saída
output_dir = "corrigidas_projecao_horizontal"
os.makedirs(output_dir, exist_ok=True)

# Processa cada imagem da lista
for path in image_paths:
    try:
        image = imread(path)
        corrected_image, angle = deskew_image(image)
        
        print(f"{path} -> Ângulo estimado de inclinação: {angle:.2f} graus")
        
        # Salva apenas a imagem corrigida
        output_path = os.path.join(output_dir, f"corrigida_{os.path.basename(path)}")
        imsave(output_path, (corrected_image * 255).astype(np.uint8))
        
    except Exception as e:
        print(f"Erro ao processar {path}: {str(e)}")

print("Processamento concluído. Imagens corrigidas salvas na pasta 'corrigidas'")
