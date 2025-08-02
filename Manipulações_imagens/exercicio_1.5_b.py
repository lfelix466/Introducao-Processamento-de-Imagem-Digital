import numpy as np
from skimage import io

# Carregar a imagem original
imagem = io.imread('monalisa.png')

# Separando os canais R, G e B (matrizes separadas para cada canal)
R = imagem[:, :, 0]
G = imagem[:, :, 1]
B = imagem[:, :, 2]

# Aplicando a fórmula para cada pixel, usando operações vetorizadas
nova_imagem = 0.2989 * R + 0.5870 * G + 0.1140 * B

# Salvando a image
nova_imagem = (nova_imagem).astype(np.uint8)
io.imsave('imagem_1_5_b.png', nova_imagem)