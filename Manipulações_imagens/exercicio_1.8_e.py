import numpy as np
from skimage import io

# Carregar a imagem original
imagem = io.imread('city.png')

# Verificar as dimensões da imagem
altura, largura = imagem.shape[:2]

# Dividir a imagem na metade superior e inferior
metade_superior = imagem[:altura//2, :]
metade_inferior = imagem[altura//2:, :]

# Espelhar a metade superior na metade inferior
nova_imagem = imagem.copy()
nova_imagem[altura//2:, :] = np.flipud(metade_superior)

# Salvando a nova imagem
io.imsave('imagem_1_8_e.png', nova_imagem)