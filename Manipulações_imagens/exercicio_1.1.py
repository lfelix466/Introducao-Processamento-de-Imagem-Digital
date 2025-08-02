from skimage import io, color
from scipy.ndimage import gaussian_filter
from skimage import img_as_ubyte
import numpy as np

# Carregar a imagem
imagem = io.imread('watch.png')

# Converter a imagem para tons de cinza
imagem_cinza = color.rgb2gray(imagem)

# Aplicar o desfoque gaussiano com uma máscara de 21x21
imagem_desfocada = gaussian_filter(imagem_cinza, sigma=3)  # sigma controla a intensidade do desfoque

# Dividir a imagem original pela imagem desfocada para realçar os contornos
imagem_realçada = imagem_cinza / imagem_desfocada

# Normalizar a imagem realçada para garantir que os valores estejam entre 0 e 1
imagem_realçada = np.clip(imagem_realçada, 0, 1)

# Aplicar um limiar para realçar apenas os contornos e deixar o fundo branco
threshold = 0.8
imagem_threshold = imagem_realçada > threshold  # Deixa as bordas mais escuras

# Salvar a imagem realçada (contornos) no formato correto
# Convertendo para uint8, multiplicando por 255 para trazer os valores para a faixa [0, 255]
imagem_realçada_uint8 = (imagem_realçada * 255).astype(np.uint8)

# Salvar a imagem
imagem_threshold_uint8 = img_as_ubyte(imagem_threshold)
io.imsave('imagem_1.1.png', imagem_threshold_uint8)
