import numpy as np
from skimage import io

# Carregar a imagem original
imagem = io.imread('baboon_monocromatica.png')

# Obter as dimensões da imagem
altura, largura = imagem.shape

# Calcular o tamanho de cada bloco (agora 4x4, então 16 pedaços)
bloco_altura = altura // 4
bloco_largura = largura // 4

# Dividir a imagem em 16 blocos usando indexação
blocos = [imagem[i*bloco_altura:(i+1)*bloco_altura, j*bloco_largura:(j+1)*bloco_largura] 
          for i in range(4) for j in range(4)]

# Definir a ordem manual dos blocos. Cada número na lista refere-se a um índice do bloco na lista `blocos`.
# A lista abaixo representa a ordem dos blocos no mosaico, por exemplo, [0, 1, 2, 3,..., 15]
ordem_manual = [
    5,  10,  12,  2,
    7,  15,  0,  8,
    11,  13, 1, 6,
   3, 14, 9, 4
]

# Criar o mosaico com os blocos reorganizados conforme a ordem manual
mosaico = np.zeros_like(imagem)  # Nova imagem de mesmo tamanho

# Reorganizar os blocos na nova imagem de acordo com a ordem definida
for i in range(4):
    for j in range(4):
        bloco_index = ordem_manual[i*4 + j]  # Pega o índice do bloco na ordem manual
        mosaico[i*bloco_altura:(i+1)*bloco_altura, j*bloco_largura:(j+1)*bloco_largura] = blocos[bloco_index]

imagem_mosaico = (mosaico).astype(np.uint8)
# Salvar a imagem
io.imsave('imagem_1_3.png', imagem_mosaico)
