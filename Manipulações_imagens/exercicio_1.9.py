import numpy as np
from skimage import io

# Carregar a imagem original
imagem = io.imread('baboon_monocromatica.png')
novaImagem = imagem/255

# Quantização para 256 níveis (imagem original já está nesse formato)
imagem256Niveis = imagem

imagem2Niveis = np.where(novaImagem > 0.5, 255, 0)

imagem4Niveis = np.where(novaImagem > 0.75, 255, 
                          np.where(novaImagem > 0.5, 128,
                                    np.where(novaImagem > 0.25, 64, 0)))
imagem8Niveis = np.where(novaImagem > 0.875, 255, 
                         np.where(novaImagem > 0.75, (255-32),
                                  np.where(novaImagem > 0.625, (255-64),
                                           np.where(novaImagem > 0.5, (255-96),
                                                    np.where(novaImagem > 0.375, (255-128),
                                                             np.where(novaImagem > 0.25, (255-160),
                                                                      np.where(novaImagem > 0.125, (255-192), 0)))))))

imagem256Niveis = (imagem256Niveis).astype(np.uint8)
io.imsave('imagem_1_9(256_niveis).png', imagem256Niveis)

imagem8Niveis = (imagem8Niveis).astype(np.uint8)
io.imsave('imagem_1_9(8_niveis).png', imagem8Niveis)

imagem4Niveis = (imagem4Niveis).astype(np.uint8)
io.imsave('imagem_1_9(4_niveis).png', imagem4Niveis)

imagem2Niveis = (imagem2Niveis).astype(np.uint8)
io.imsave('imagem_1_9(2_niveis).png', imagem2Niveis)