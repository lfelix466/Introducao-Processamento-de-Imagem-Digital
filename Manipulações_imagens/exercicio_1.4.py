import numpy as np
from skimage import io

# Carregar a imagem original
imagem = io.imread('watch.png')

# Definir a matriz de transformação (como uma matriz de filtro de sepia)
matriz = np.array([[0.393,  0.769,  0.189],
                   [0.349,  0.686,  0.168],
                   [0.272,  0.534,  0.131]])

# Verificar se a imagem tem 3 canais (RGB)
if imagem.shape[2] == 3:
    # Aplicar a multiplicação da matriz a cada pixel
    imagem_transformada = np.dot(imagem[..., :3], matriz.T)
    
    # Garantir que os valores da imagem transformada estão no intervalo de 0 a 255
    imagem_transformada = np.clip(imagem_transformada, 0, 255).astype(np.uint8)

    imagemEnvelhecida = (imagem_transformada).astype(np.uint8)

    # Salvar a imagem
    io.imsave('imagem_1_4.png', imagemEnvelhecida)
else:
    print("A imagem não tem 3 canais (RGB).")