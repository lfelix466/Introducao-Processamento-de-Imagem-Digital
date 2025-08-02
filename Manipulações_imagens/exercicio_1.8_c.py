import numpy as np
from skimage import io

# Carregar a imagem original
imagem = io.imread('city.png')

# Aplicar a transformação linear
novaImagem = imagem * 0.392 + 100

# Limitar os valores dos pixels para que não ultrapassem 200
novaImagem = np.clip(imagem, 100, 200)

# Convertendo para o tipo uint8 para salvar a imagem corretamente
novaImagem = novaImagem.astype(np.uint8)

# Salvando a nova imagem (se desejar)
io.imsave('imagem_1_8_c.png', novaImagem)