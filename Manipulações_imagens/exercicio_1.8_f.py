import numpy as np
from skimage import io

# Carregar a imagem original
imagem = io.imread('city.png')

# Aplicar o espelhamento vertical (invertendo as linhas)
nova_imagem = np.flipud(imagem)

io.imsave('imagem_1_8_f.png', nova_imagem)