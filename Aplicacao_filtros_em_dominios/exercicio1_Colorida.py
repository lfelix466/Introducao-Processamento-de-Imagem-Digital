import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Definir os filtros de difusão de erro
Floyd_Steinberg = np.array([
    [0, 0, 7/16],
    [3/16, 5/16, 1/16]
])

Stevenson_Arce = np.array([
    [0, 0, 0, 0, 0, 32/200, 0],
    [12/200, 0, 26/200, 0, 30/200, 0, 16/200],
    [0, 12/200, 0, 26/200, 0, 12/200, 0],
    [5/200, 0, 12/200, 0, 12/200, 0, 5/200],
])

Burkes = np.array([
    [0, 0, 0, 8/32, 4/32],
    [2/32, 4/32, 8/32, 4/32, 2/32],
])

Sierra = np.array([
    [0, 0, 0, 5/32, 3/32],
    [2/32, 4/32, 5/32, 4/32, 2/32],
    [0, 2/32, 3/32, 2/32, 0],
])

Stucki = np.array([
    [0, 0, 0, 8/42, 4/42],
    [2/42, 4/42, 8/42, 4/42, 2/42],
    [1/42, 2/42, 4/42, 2/42, 1/42],
])

Jarvis_Judice_Ninke = np.array([
    [0, 0, 0, 7/48, 5/48],
    [3/48, 5/48, 7/48, 5/48, 3/48],
    [1/48, 3/48, 5/48, 3/48, 1/48],
])

# Criar versões espelhadas dos filtros
Floyd_Steinberg_mirror = np.fliplr(Floyd_Steinberg)
Stevenson_Arce_mirror = np.fliplr(Stevenson_Arce)
Burkes_mirror = np.fliplr(Burkes)
Sierra_mirror = np.fliplr(Sierra)
Stucki_mirror = np.fliplr(Stucki)
Jarvis_Judice_Ninke_mirror = np.fliplr(Jarvis_Judice_Ninke)

# Carregar a imagem colorida
image_path = "baboon_colorida.png"
original_image = Image.open(image_path)
img_array = np.array(original_image, dtype=np.float32) / 255.0

def apply_error_diffusion_channel(channel, filter_kernel):
    """Aplica difusão de erro em um único canal da imagem"""
    img = channel.copy()
    height, width = img.shape
    filter_height, filter_width = filter_kernel.shape
    
    pad_left = filter_width // 2
    pad_right = filter_width - pad_left - 1
    pad_top = filter_height - 1
    
    padded_img = np.pad(img, ((0, pad_top), (pad_left, pad_right)), mode='constant', constant_values=0)
    
    for y in range(height):
        if y % 2 == 0:  # Esquerda para direita
            for x in range(width):
                old_pixel = padded_img[y, x]
                new_pixel = 1.0 if old_pixel > 0.5 else 0.0
                error = old_pixel - new_pixel
                padded_img[y, x] = new_pixel
                    
                for fy in range(filter_height):
                    for fx in range(filter_width):
                        if filter_kernel[fy, fx] != 0:
                            padded_img[y + fy, x + fx - pad_left] += error * filter_kernel[fy, fx]
        else:  # Direita para esquerda
            for x in range(width-1, -1, -1):
                old_pixel = padded_img[y, x]
                new_pixel = 1.0 if old_pixel > 0.5 else 0.0
                error = old_pixel - new_pixel
                padded_img[y, x] = new_pixel
                    
                for fy in range(filter_height):
                    for fx in range(filter_width):
                        mirrored_value = filter_kernel[fy, filter_width - 1 - fx]
                        if mirrored_value != 0:
                            padded_img[y + fy, x + fx - pad_left] += error * mirrored_value
    return padded_img[:height, pad_left:pad_left+width]

def apply_error_diffusion_color(image, filter_kernel):
    """Aplica difusão de erro em cada canal RGB da imagem"""
    # Separar os canais
    r = image[:, :, 0]
    g = image[:, :, 1]
    b = image[:, :, 2]
    
    # Aplicar difusão de erro em cada canal
    r_diffused = apply_error_diffusion_channel(r, filter_kernel)
    g_diffused = apply_error_diffusion_channel(g, filter_kernel)
    b_diffused = apply_error_diffusion_channel(b, filter_kernel)
    
    # Combinar os canais novamente
    result = np.stack([r_diffused, g_diffused, b_diffused], axis=2)
    return result

# Lista de filtros com nomes
filters = [
    (Floyd_Steinberg, Floyd_Steinberg_mirror, "Floyd-Steinberg"),
    (Stevenson_Arce, Stevenson_Arce_mirror, "Stevenson-Arce"),
    (Burkes, Burkes_mirror, "Burkes"),
    (Sierra, Sierra_mirror, "Sierra"),
    (Stucki, Stucki_mirror, "Stucki"),
    (Jarvis_Judice_Ninke, Jarvis_Judice_Ninke_mirror, "Jarvis-Judice-Ninke")
]

# Aplicar difusão de erro para cada filtro
results = {}
for filter_normal, filter_mirror, name in filters:
    diffused_img = apply_error_diffusion_color(img_array, filter_normal)
    results[name] = diffused_img

# Salvar as imagens resultantes
for name, img in results.items():
    output_img = Image.fromarray((img * 255).astype(np.uint8))
    output_img.save(f"baboon_color_{name.replace('-', '_')}_alternado.png")