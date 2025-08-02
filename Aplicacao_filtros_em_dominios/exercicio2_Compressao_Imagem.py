import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.util import img_as_float
from skimage import io
from skimage.util import img_as_ubyte

# Passo 1: Carregar a imagem em escala de cinza
image = imread('baboon_colorida.png') 
if image.ndim == 3:
    image = rgb2gray(image)
image = img_as_float(image)  # Converter para float no intervalo [0, 1]

# Passo 2: Aplicar a Transformada de Fourier
fourier = np.fft.fft2(image)

# Passo 3: Centralizar o espectro
fourier_shifted = np.fft.fftshift(fourier)
magnitude_spectrum = np.log(np.abs(fourier_shifted) + 1)  # Espectro em magnitude (log para visualização)

# Função para compressão no domínio da frequência
def compress_by_threshold(fourier_data, threshold_ratio=0.05):
    magnitude = np.abs(fourier_data)
    threshold_value = np.quantile(magnitude, 1 - threshold_ratio)
    compressed_fourier = np.where(magnitude >= threshold_value, fourier_data, 0)
    return compressed_fourier

# Aplicar compressão na imagem
threshold_ratio = 0.0009  # Ajuste: menor valor = mais compressão
fourier_compressed = compress_by_threshold(fourier_shifted, threshold_ratio)
image_compressed = np.abs(np.fft.ifft2(np.fft.ifftshift(fourier_compressed)))

# Função para plotar histogramas
def plot_histogram(image, title, filename):
    plt.figure()
    plt.hist(image.ravel(), bins=256, range=(0.0, 1.0), fc='black', ec='black')
    plt.title(title)
    plt.xlabel('Intensidade de Pixel')
    plt.ylabel('Frequência')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

# Salvar imagens
plt.imsave('imagem_original.png', image, cmap='gray')
plt.imsave('imagem_comprimida.png', image_compressed, cmap='gray')

# Salvar histogramas
plot_histogram(image, 'Histograma da Imagem Original', 'histograma_original.png')
plot_histogram(image_compressed, 'Histograma da Imagem Comprimida', 'histograma_comprimida.png')