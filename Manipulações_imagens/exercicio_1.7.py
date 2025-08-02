import numpy as np
from skimage import io

# Carregar a imagem original
imagemA = io.imread('baboon_monocromatica.png')
imagemB = io.imread('butterfly.png')

# Aplicar as porcentagens
novaImagem1 = imagemA * 0.2 + imagemB * 0.8
novaImagem2 = imagemA * 0.5 + imagemB * 0.5
novaImagem3 = imagemA * 0.8 + imagemB * 0.2

# Salvando
imagem_bit8 = (novaImagem1).astype(np.uint8)
io.imsave('imagem_1_7(exemplo1).png', imagem_bit8)

imagem_bit8 = (novaImagem2).astype(np.uint8)
io.imsave('imagem_1_7(exemplo2).png', imagem_bit8)

imagem_bit8 = (novaImagem3).astype(np.uint8)
io.imsave('imagem_1_7(exemplo3).png', imagem_bit8)