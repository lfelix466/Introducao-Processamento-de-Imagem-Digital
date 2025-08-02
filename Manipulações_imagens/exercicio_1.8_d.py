import numpy as np
from skimage import io

# Carregar a imagem original
imagem = io.imread('city.png')

# Inicializando novaImagem como uma cópia da imagem original
novaImagem = imagem.copy()

# Invertendo os pixels das linhas pares (0, 2, 4, ...)
for i in range(0, imagem.shape[0], 2):  # percorre as linhas pares
    novaImagem[i, :] = imagem[i, ::-1]  # inverte as colunas da linha i

# Convertendo para o tipo uint8
novaImagem = novaImagem.astype(np.uint8)

# Salvando a nova imagem
io.imsave('imagem_1_8_d.png', novaImagem)