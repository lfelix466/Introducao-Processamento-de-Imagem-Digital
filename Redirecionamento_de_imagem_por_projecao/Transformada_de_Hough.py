import numpy as np
from skimage.io import imread, imsave
from skimage.color import rgb2gray
from skimage.filters import sobel
from skimage.feature import canny
from skimage.transform import rotate, hough_line, hough_line_peaks
import os

def detect_edges(image):
    if image.ndim == 3:
        gray = rgb2gray(image)
    else:
        gray = image
    edges = np.abs(sobel(gray))
    return edges

def estimate_skew_angle_hough(image, sigma=1.0, low_threshold=0.1, high_threshold=0.3):
    """
    Estima o ângulo de inclinação (skew) de uma imagem de documento usando a transformada de Hough.

    Parâmetros:
        image: Matriz da imagem de entrada (em tons de cinza ou colorida).
        sigma: Desvio padrão para a detecção de bordas de Canny.
        low_threshold: Limite inferior para a detecção de bordas de Canny.
        high_threshold: Limite superior para a detecção de bordas de Canny.

    Retorna:
        best_angle: Ângulo estimado de inclinação em graus. Valores positivos giram a imagem no sentido anti-horário.
    """
    # Converte para escala de cinza, se necessário
    if image.ndim == 3:
        gray = rgb2gray(image)
    else:
        gray = image

    # Detecta bordas (binário) com Canny
    edges = canny(gray, sigma=sigma, low_threshold=low_threshold, high_threshold=high_threshold)

    # Hough transform
    hspace, angles, distances = hough_line(edges)
    accum, angle_peaks, dist_peaks = hough_line_peaks(hspace, angles, distances)

    # Converte de radianos para graus
    angle_degrees = np.rad2deg(angle_peaks)

    # Remapeia normales de [-90, +90) para [0, 180)
    angle_degrees = np.mod(angle_degrees, 180.0)

    # A orientação da linha = normal − 90°
    line_angles = angle_degrees - 90.0

    # Ajusta para faixa [-90, +90]
    line_angles[line_angles < -90] += 180
    line_angles[line_angles >  90] -= 180

    # Usa a mediana dos ângulos como estimativa de skew
    if len(line_angles) > 0:
        best_angle = np.median(line_angles)
    else:
        best_angle = 0.0

    return best_angle

def rotate_image(img, angle):
    """
    Gira uma imagem pelo ângulo fornecido (em graus), expandindo a saída para se ajustar.
    """
    if img.dtype != np.float64:
        img = img.astype(np.float64) / 255.0
    return rotate(img, angle, resize=True, mode='constant', cval=1.0, preserve_range=True)

def deskew_image_hough(image):
    """
    Detecta e corrige a inclinação (skew) na imagem de entrada usando um método baseado na transformada de Hough.

    Retorna:
        corrected: A imagem corrigida (sem inclinação).
        angle: Ângulo estimado de inclinação em graus.
    """
    # Remove canal alfa, se existir
    if image.ndim == 3 and image.shape[-1] == 4:
        image = image[:, :, :3]

    angle = estimate_skew_angle_hough(image)
    corrected = rotate_image(image, angle)
    return corrected, angle

if __name__ == '__main__':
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
    output_dir = "corrigidas_transformada_de_hough"
    os.makedirs(output_dir, exist_ok=True)

    for path in image_paths:
        try:
            image = imread(path)
            corrected_image, angle = deskew_image_hough(image)
            print(f"{path} -> Ângulo estimado de inclinação (Hough): {angle:.2f} graus")
            output_path = os.path.join(output_dir, f"hough_{os.path.basename(path)}")
            imsave(output_path, (corrected_image * 255).astype(np.uint8))
        except Exception as e:
            print(f"Erro ao processar {path}: {str(e)}")

    print("Processamento concluído. Imagens corrigidas salvas na pasta 'corrigidas_hough'")
