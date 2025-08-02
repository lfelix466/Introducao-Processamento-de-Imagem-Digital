import os
import numpy as np
import matplotlib.pyplot as plt
from skimage import io, img_as_float, img_as_ubyte
from skimage.color import rgba2rgb

def interpolacao_vizinho_mais_proximo(imagem, x, y):
    x_arred = int(round(x))
    y_arred = int(round(y))
    if 0 <= x_arred < imagem.shape[1] and 0 <= y_arred < imagem.shape[0]:
        return imagem[y_arred, x_arred]
    else:
        return 0

def transformar_imagem(imagem, escala=1.0, angulo_graus=0.0):
    angulo_rad = np.deg2rad(angulo_graus)
    cos_a = np.cos(-angulo_rad)
    sin_a = np.sin(-angulo_rad)
    matriz_rotacao = np.array([[cos_a, -sin_a],
                               [sin_a,  cos_a]])

    # Tamanho original escalado
    altura_escalada = round(imagem.shape[0] * escala)
    largura_escalada = round(imagem.shape[1] * escala)

    # Coordenadas dos 4 cantos da imagem original
    cantos = np.array([
        [-largura_escalada / 2, -altura_escalada / 2],
        [ largura_escalada / 2, -altura_escalada / 2],
        [ largura_escalada / 2,  altura_escalada / 2],
        [-largura_escalada / 2,  altura_escalada / 2]
    ])

    # Aplica a rotação nos cantos
    cantos_rotacionados = np.dot(cantos, matriz_rotacao.T)

    # Calcula a caixa mínima que contém os cantos rotacionados
    min_coord = cantos_rotacionados.min(axis=0)
    max_coord = cantos_rotacionados.max(axis=0)

    largura_saida = int(np.ceil(max_coord[0] - min_coord[0]))
    altura_saida = int(np.ceil(max_coord[1] - min_coord[1]))

    # Cria imagem de saída
    imagem_saida = np.zeros((altura_saida, largura_saida, imagem.shape[2])) if imagem.ndim == 3 else np.zeros((altura_saida, largura_saida))

    centro_entrada = np.array([imagem.shape[1] / 2, imagem.shape[0] / 2])
    centro_saida = np.array([largura_saida / 2, altura_saida / 2])

    for y_out in range(altura_saida):
        for x_out in range(largura_saida):
            coord_saida = np.array([x_out, y_out]) - centro_saida
            coord_escalada = coord_saida / escala
            coord_entrada = matriz_rotacao @ coord_escalada + centro_entrada
            x_in, y_in = coord_entrada
            imagem_saida[y_out, x_out] = interpolacao_vizinho_mais_proximo(imagem, x_in, y_in)

    return imagem_saida

print("=== Início do processamento ===")

# === Carregamento das imagens ===
img1 = img_as_float(io.imread("objetos1.png"))
img2 = img_as_float(io.imread("objetos2.png"))
img3 = img_as_float(io.imread("objetos3.png"))
img4 = img_as_float(io.imread("watch.png"))

# Converte para RGB se necessário
if img1.shape[-1] == 4:
    img1 = rgba2rgb(img1)
if img2.shape[-1] == 4:
    img2 = rgba2rgb(img2)
if img3.shape[-1] == 4:
    img3 = rgba2rgb(img3)
if img4.shape[-1] == 4:
    img4 = rgba2rgb(img4)

# === Parâmetros de transformação ===
escala = 0.5
angulo = 0

# === Aplica transformação ===
img_transformada1 = transformar_imagem(img1, escala=escala, angulo_graus=angulo)
img_transformada2 = transformar_imagem(img2, escala=escala, angulo_graus=angulo)
img_transformada3 = transformar_imagem(img3, escala=escala, angulo_graus=angulo)
img_transformada4 = transformar_imagem(img4, escala=escala, angulo_graus=angulo)

# === Cria pasta de saída ===
pasta_saida = "Exercicio2.1_output_objects"
os.makedirs(pasta_saida, exist_ok=True)

# === Salva imagens transformadas ===
io.imsave(os.path.join(pasta_saida, "img_transformada1.png"), img_as_ubyte(img_transformada1))
io.imsave(os.path.join(pasta_saida, "img_transformada2.png"), img_as_ubyte(img_transformada2))
io.imsave(os.path.join(pasta_saida, "img_transformada3.png"), img_as_ubyte(img_transformada3))
io.imsave(os.path.join(pasta_saida, "img_transformada4.png"), img_as_ubyte(img_transformada4))

print("=== Processamento concluído ===")
