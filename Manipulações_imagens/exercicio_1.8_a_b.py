import numpy as np
from skimage import io

# Carregar a imagem original
imagem = io.imread('city.png')
novaImagem = 255 - imagem

novaImagem = (novaImagem).astype(np.uint8)
io.imsave('imagem_1_8_a_b.png', novaImagem)