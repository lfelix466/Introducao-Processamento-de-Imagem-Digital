import numpy as np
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
magnitude_spectrum = np.log(np.abs(fourier_shifted) + 1)

# Normalizar o espectro
magnitude_spectrum_norm = (magnitude_spectrum - magnitude_spectrum.min()) / \
                          (magnitude_spectrum.max() - magnitude_spectrum.min())

# Dimensões e centro
rows, cols = image.shape
crow, ccol = rows // 2, cols // 2

# Funções para criação de máscaras
def create_lowpass_mask(radius):
    mask = np.zeros((rows, cols), dtype=np.float32)
    y, x = np.ogrid[:rows, :cols]
    mask_area = (x - ccol)**2 + (y - crow)**2 <= radius**2
    mask[mask_area] = 1
    return mask

def create_highpass_mask(radius):
    return 1 - create_lowpass_mask(radius)

def create_bandpass_mask(radius_inner, radius_outer):
    mask = np.zeros((rows, cols), dtype=np.float32)
    y, x = np.ogrid[:rows, :cols]
    mask_area = ((x - ccol)**2 + (y - crow)**2 >= radius_inner**2) & \
                ((x - ccol)**2 + (y - crow)**2 <= radius_outer**2)
    mask[mask_area] = 1
    return mask

def create_bandstop_mask(radius_inner, radius_outer):
    return 1 - create_bandpass_mask(radius_inner, radius_outer)

# Parâmetros dos filtros
lowpass_radius = 60
highpass_radius = 120
bandpass_inner, bandpass_outer = 25, 130
bandstop_inner, bandstop_outer = 20, 90

# Máscaras
lowpass_mask = create_lowpass_mask(lowpass_radius)
highpass_mask = create_highpass_mask(highpass_radius)
bandpass_mask = create_bandpass_mask(bandpass_inner, bandpass_outer)
bandstop_mask = create_bandstop_mask(bandstop_inner, bandstop_outer)

# Aplicar os filtros
filtered_lowpass = fourier_shifted * lowpass_mask
filtered_highpass = fourier_shifted * highpass_mask
filtered_bandpass = fourier_shifted * bandpass_mask
filtered_bandstop = fourier_shifted * bandstop_mask

# Espectros filtrados normalizados
def normalize_spectrum(filtered):
    spectrum = np.log(np.abs(filtered) + 1)
    return (spectrum - spectrum.min()) / (spectrum.max() - spectrum.min())

filtered_lowpass_spectrum_norm = normalize_spectrum(filtered_lowpass)
filtered_highpass_spectrum_norm = normalize_spectrum(filtered_highpass)
filtered_bandpass_spectrum_norm = normalize_spectrum(filtered_bandpass)
filtered_bandstop_spectrum_norm = normalize_spectrum(filtered_bandstop)

# Função para Transformada Inversa
def inverse_fourier(filtered):
    f_ishift = np.fft.ifftshift(filtered)
    img_filtered = np.fft.ifft2(f_ishift)
    return np.abs(img_filtered)

# Imagens filtradas
image_inverse = inverse_fourier(fourier_shifted)
image_lowpass = inverse_fourier(filtered_lowpass)
image_highpass = inverse_fourier(filtered_highpass)
image_bandpass = inverse_fourier(filtered_bandpass)
image_bandstop = inverse_fourier(filtered_bandstop)

io.imsave('imagem_original.png', img_as_ubyte(image))
io.imsave('espectro_Fourier(magnitude).png', img_as_ubyte(magnitude_spectrum_norm))
io.imsave('imagem_inversa_Fourier.png', img_as_ubyte(image_inverse))
io.imsave('nucleo_passaBaixa.png', img_as_ubyte(filtered_lowpass_spectrum_norm))
io.imsave('imagem_passaBaixa.png', img_as_ubyte(image_lowpass))
io.imsave('nucleo_passaAlta.png', img_as_ubyte(filtered_highpass_spectrum_norm))
io.imsave('imagem_passaAlta.png', img_as_ubyte(image_highpass))
io.imsave('nucleo_passaFaixa.png', img_as_ubyte(filtered_bandpass_spectrum_norm))
io.imsave('imagem_passaFaixa.png', img_as_ubyte(image_bandpass))
io.imsave('nucleo_rejeitaFaixa.png', img_as_ubyte(filtered_bandstop_spectrum_norm))
io.imsave('imagem_rejeitaFaixa.png', img_as_ubyte(image_bandstop))