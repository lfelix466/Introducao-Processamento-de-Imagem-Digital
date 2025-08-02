import numpy as np
from skimage import io, color
from scipy.signal import convolve2d

# Carregar a imagem original
imagem = io.imread('watch.png')

# Converter a imagem para tons de cinza (escala de cinza)
imagem_cinza = color.rgb2gray(imagem)

# Define os filtros
h1 = np.array([
    [0, 0, -1, 0, 0],
    [0, -1, -2, -1, 0],
    [-1, -2, 16, -2, -1],
    [0, -1, -2, -1, 0],
    [0, 0, -1, 0, 0]])

h2 = (1/256) * np.array([
    [1, 4, 6, 4, 1],
    [4, 16, 24, 16, 4],
    [6, 24, 36, 24, 6],
    [4, 16, 24, 16, 4],
    [1, 4, 6, 4, 1]
])

h3 = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
])

h4 = np.array([
    [-1, -2, -1],
    [0, 0, 0],
    [1, 2, 1]
])

h5 = np.array([
    [-1, -1, -1],
    [-1, 8, -1],
    [-1, -1, -1]
])

h6 = (1/9) * np.array([
    [1, 1, 1],
    [1, 1, 1],
    [1, 1, 1]
])

h7 = np.array([
    [-1, -1, 2],
    [-1, 2, -1],
    [2, -1, -1]
])

h8 = np.array([
    [2, -1, -1],
    [-1, 2, -1],
    [-1, -1, 2]
])

h9 = (1/9) * np.array([
    [1, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 0, 1]
])

h10 = (1/8) * np.array([
    [-1, -1, -1, -1, -1],
    [-1, 2, 2, 2, -1],
    [-1, 2, 8, 2, -1],
    [-1, 2, 2, 2, -1],
    [-1, -1, -1, -1, -1]
])

h11 = np.array([
    [-1, -1, 0],
    [-1, 0, 1],
    [0, 1, 1]
])

# Opção 1: Normalizar o filtro combinado
h_combinado = np.sqrt(h3**2 + h4**2)
h_combinado = h_combinado / np.sum(np.abs(h_combinado))  # Normaliza para manter a escala

# Aplicar a convolução com o filtro h1, usando reflexão nas bordas
imagem_filtrada_h1 = convolve2d(imagem_cinza, h1, mode='same', boundary='symm')
imagem_filtrada_h2 = convolve2d(imagem_cinza, h2, mode='same', boundary='symm')
imagem_filtrada_h3 = convolve2d(imagem_cinza, h3, mode='same', boundary='symm')
imagem_filtrada_h4 = convolve2d(imagem_cinza, h4, mode='same', boundary='symm')
imagem_filtrada_h5 = convolve2d(imagem_cinza, h5, mode='same', boundary='symm')
imagem_filtrada_h6 = convolve2d(imagem_cinza, h6, mode='same', boundary='symm')
imagem_filtrada_h7 = convolve2d(imagem_cinza, h7, mode='same', boundary='symm')
imagem_filtrada_h8 = convolve2d(imagem_cinza, h8, mode='same', boundary='symm')
imagem_filtrada_h9 = convolve2d(imagem_cinza, h9, mode='same', boundary='symm')
imagem_filtrada_h10 = convolve2d(imagem_cinza, h10, mode='same', boundary='symm')
imagem_filtrada_h11 = convolve2d(imagem_cinza, h11, mode='same', boundary='symm')
imagem_filtrada_hCombinada = convolve2d(imagem_cinza, h_combinado, mode='same', boundary='symm')

# Normalizar a imagem para garantir que os valores estejam no intervalo [0, 255]
imagem_filtrada_h1 = np.clip(imagem_filtrada_h1 * 255, 0, 255).astype(np.uint8)
imagem_filtrada_h2 = np.clip(imagem_filtrada_h2 * 255, 0, 255).astype(np.uint8)
imagem_filtrada_h3 = np.clip(imagem_filtrada_h3 * 255, 0, 255).astype(np.uint8)
imagem_filtrada_h4 = np.clip(imagem_filtrada_h4 * 255, 0, 255).astype(np.uint8)
imagem_filtrada_h5 = np.clip(imagem_filtrada_h5 * 255, 0, 255).astype(np.uint8)
imagem_filtrada_h6 = np.clip(imagem_filtrada_h6 * 255, 0, 255).astype(np.uint8)
imagem_filtrada_h7 = np.clip(imagem_filtrada_h7 * 255, 0, 255).astype(np.uint8)
imagem_filtrada_h8 = np.clip(imagem_filtrada_h8 * 255, 0, 255).astype(np.uint8)
imagem_filtrada_h9 = np.clip(imagem_filtrada_h9 * 255, 0, 255).astype(np.uint8)
imagem_filtrada_h10 = np.clip(imagem_filtrada_h10 * 255, 0, 255).astype(np.uint8)
imagem_filtrada_h11 = np.clip(imagem_filtrada_h11 * 255, 0, 255).astype(np.uint8)
imagem_filtrada_hCombinada = np.clip(imagem_filtrada_hCombinada * 255, 0, 255).astype(np.uint8)

# Salvar a imagem filtrada
io.imsave('imagem_1_10_h1.png', imagem_filtrada_h1)
io.imsave('imagem_1_10_h2.png', imagem_filtrada_h2)
io.imsave('imagem_1_10_h3.png', imagem_filtrada_h3)
io.imsave('imagem_1_10_h4.png', imagem_filtrada_h4)
io.imsave('imagem_1_10_h5.png', imagem_filtrada_h5)
io.imsave('imagem_1_10_h6.png', imagem_filtrada_h6)
io.imsave('imagem_1_10_h7.png', imagem_filtrada_h7)
io.imsave('imagem_1_10_h8.png', imagem_filtrada_h8)
io.imsave('imagem_1_10_h9.png', imagem_filtrada_h9)
io.imsave('imagem_1_10_h10.png', imagem_filtrada_h10)
io.imsave('imagem_1_10_h11.png', imagem_filtrada_h11)
io.imsave('imagem_1_10_hCombinada.png', imagem_filtrada_hCombinada)