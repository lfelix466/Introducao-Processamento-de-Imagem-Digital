import numpy as np
from skimage import io

# Carregar a imagem
imagem = io.imread('baboon_monocromatica.png')

# Normalizar a imagem de 0-255 para 0-1
imagem_normalizada = imagem / 255.0

imagem_gama_1_5 = (imagem_normalizada**(1/1.5))*255.0
imagem_gama_1_5 = (imagem_gama_1_5).astype(np.uint8)

imagem_gama_2_5 = (imagem_normalizada**(1/2.5))*255.0
imagem_gama_2_5 = (imagem_gama_2_5).astype(np.uint8)

imagem_gama_3_5 = (imagem_normalizada**(1/3.5))*255.0
imagem_gama_3_5 = (imagem_gama_3_5).astype(np.uint8)

# Salvar a imagem
io.imsave('imagem_1_2(gama_1_5).png', imagem_gama_1_5)
io.imsave('imagem_1_2(gama_2_5).png', imagem_gama_2_5)
io.imsave('imagem_1_2(gama_3_5).png', imagem_gama_3_5)