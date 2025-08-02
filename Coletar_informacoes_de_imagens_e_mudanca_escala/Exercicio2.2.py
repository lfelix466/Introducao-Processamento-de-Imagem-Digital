import os
import numpy as np
from skimage import io, img_as_float, img_as_ubyte
from skimage.color import rgba2rgb

def interpolacao_bilinear(imagem, x, y):
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1 = x0 + 1
    y1 = y0 + 1

    dx = x - x0
    dy = y - y0

    if (x0 < 0 or y0 < 0 or x1 >= imagem.shape[1] or y1 >= imagem.shape[0]):
        return 0  # Fora dos limites

    f00 = imagem[y0, x0]
    f10 = imagem[y0, x1]
    f01 = imagem[y1, x0]
    f11 = imagem[y1, x1]
    
    resultado = (1 - dx) * (1 - dy) * f00 + dx * (1 - dy) * f10 + (1 - dx) * dy * f01 + dx * dy * f11

    return resultado

def transformar_imagem_bilinear(imagem, escala=1.0, angulo_graus=0.0):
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
            imagem_saida[y_out, x_out] = interpolacao_bilinear(imagem, x_in, y_in)

    return imagem_saida

print("=== Início do processamento ===")

# === Lista de imagens ===
arquivos_imagens = ["objetos1.png", "objetos2.png", "objetos3.png",  "watch.png"]
escala = 0.5
angulo = 0  # graus

# Criar pasta de saída, se não existir
pasta_saida = "Exercicio2.2_output_objects"
os.makedirs(pasta_saida, exist_ok=True)

# === Processamento em lote ===
for nome_arquivo in arquivos_imagens:
    imagem = img_as_float(io.imread(nome_arquivo))
    if imagem.shape[-1] == 4:
        imagem = rgba2rgb(imagem)

    imagem_transformada = transformar_imagem_bilinear(imagem, escala=escala, angulo_graus=angulo)

    # Converter para uint8 para salvar (recomendado para PNG/JPEG)
    imagem_para_salvar = img_as_ubyte(imagem_transformada)

    # Salvar imagem transformada
    nome_base = os.path.splitext(os.path.basename(nome_arquivo))[0]
    caminho_saida = os.path.join(pasta_saida, f"{nome_base}.png")
    io.imsave(caminho_saida, imagem_para_salvar)

print("=== Processamento concluído ===")