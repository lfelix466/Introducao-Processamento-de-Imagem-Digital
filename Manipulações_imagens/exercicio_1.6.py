import numpy as np
from skimage import io, color

# Carregar a imagem original
imagem = io.imread('baboon_monocromatica.png')

# Converter para escala de cinza, se necessário
if len(imagem.shape) == 3:  # Caso a imagem seja colorida
    imagem = color.rgb2gray(imagem)  # Converte para escala de cinza
    imagem = (imagem * 255).astype(np.uint8)  # Ajustar para 8 bits

# Extrair e exibir os planos de bits
for i in range(8):
    imagem_bit = (imagem & (1 << i)) >> i  # Extrai o bit e normaliza para 0 ou 1
    imagem_bit = imagem_bit * 255  
    io.imsave(f'imagem_bit_{i}.png', imagem_bit)  
