import numpy as np
from skimage import io

# Carregar a imagem original
imagem = io.imread('monalisa.png')

# Separando os canais R, G e B (matrizes separadas para cada canal)
R = imagem[:, :, 0]
G = imagem[:, :, 1]
B = imagem[:, :, 2]

# Aplicando o filtro para gerar novos canais R1, G1 e B1
R1 = R * 0.393 + G * 0.769 + B * 0.189
G1 = R * 0.349 + G * 0.686 + B * 0.168
B1 = R * 0.272 + G * 0.534 + B * 0.131

# Garantir que os valores de R1, G1 e B1 não ultrapassem 255
R1 = np.clip(R1, 0, 255)
G1 = np.clip(G1, 0, 255)
B1 = np.clip(B1, 0, 255)

# Criando a nova imagem com as cores modificadas
nova_imagem = np.stack([R1, G1, B1], axis=-1).astype(np.uint8)
io.imsave('imagem_1_5_a.png', nova_imagem)