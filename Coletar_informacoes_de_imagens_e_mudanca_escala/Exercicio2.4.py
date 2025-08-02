import os
import numpy as np
from skimage import io, img_as_float, img_as_ubyte
from skimage.color import rgba2rgb

# Função Lagrange para uma linha da imagem
def lagrange_L(imagem, x, y, n):
    y_n = int(y + n - 2)
    if y_n - 1 < 0 or y_n + 2 >= imagem.shape[0]:
        return 0

    def valor_seguro(xx, yy):
        if 0 <= xx < imagem.shape[1] and 0 <= yy < imagem.shape[0]:
            return imagem[yy, xx]
        return 0

    dx = x - int(x)
    i = int(x)

    l = (
        (-dx * (dx - 1) * (dx - 2)) * valor_seguro(i - 1, y_n) / 6 +
        ((dx + 1) * (dx - 1) * (dx - 2)) * valor_seguro(i,     y_n) / 2 +
        (- (dx + 1) * dx * (dx - 2)) * valor_seguro(i + 1, y_n) / 2 +
        ((dx + 1) * dx * (dx - 1)) * valor_seguro(i + 2, y_n) / 6
    )
    return l

# Interpolação bicúbica de Lagrange
def interpolacao_lagrange(imagem, x, y):
    dy = y - int(y)
    j = int(y)

    L = [lagrange_L(imagem, x, j, n) for n in range(1, 5)]

    resultado = (
        (-dy * (dy - 1) * (dy - 2)) * L[0] / 6 +
        ((dy + 1) * (dy - 1) * (dy - 2)) * L[1] / 2 +
        (- (dy + 1) * dy * (dy - 2)) * L[2] / 2 +
        ((dy + 1) * dy * (dy - 1)) * L[3] / 6
    )
    return resultado

# Função principal para transformar a imagem usando interpolação de Lagrange
def transformar_imagem_lagrange(imagem, escala=1.0, angulo_graus=0.0):
    angulo_rad = np.deg2rad(angulo_graus)
    cos_a = np.cos(-angulo_rad)
    sin_a = np.sin(-angulo_rad)
    matriz_rotacao = np.array([[cos_a, -sin_a],
                               [sin_a,  cos_a]])

    altura_escalada = round(imagem.shape[0] * escala)
    largura_escalada = round(imagem.shape[1] * escala)

    cantos = np.array([
        [-largura_escalada / 2, -altura_escalada / 2],
        [ largura_escalada / 2, -altura_escalada / 2],
        [ largura_escalada / 2,  altura_escalada / 2],
        [-largura_escalada / 2,  altura_escalada / 2]
    ])

    cantos_rotacionados = np.dot(cantos, matriz_rotacao.T)
    min_coord = cantos_rotacionados.min(axis=0)
    max_coord = cantos_rotacionados.max(axis=0)

    largura_saida = int(np.ceil(max_coord[0] - min_coord[0]))
    altura_saida = int(np.ceil(max_coord[1] - min_coord[1]))

    imagem_saida = np.zeros((altura_saida, largura_saida, imagem.shape[2])) if imagem.ndim == 3 else np.zeros((altura_saida, largura_saida))

    centro_entrada = np.array([imagem.shape[1] / 2, imagem.shape[0] / 2])
    centro_saida = np.array([largura_saida / 2, altura_saida / 2])

    for y_saida in range(altura_saida):
        for x_saida in range(largura_saida):
            coord_saida = np.array([x_saida, y_saida]) - centro_saida
            coord_escalada = coord_saida / escala
            coord_entrada = matriz_rotacao @ coord_escalada + centro_entrada
            x_entrada, y_entrada = coord_entrada

            if imagem.ndim == 3:
                for canal in range(imagem.shape[2]):
                    imagem_saida[y_saida, x_saida, canal] = interpolacao_lagrange(imagem[:, :, canal], x_entrada, y_entrada)
            else:
                imagem_saida[y_saida, x_saida] = interpolacao_lagrange(imagem, x_entrada, y_entrada)

    return imagem_saida

# === Parte principal ===
print("=== Início do processamento ===")

lista_arquivos = ["objetos1.png", "objetos2.png", "objetos3.png",  "watch.png"]
escala = 0.5
angulo = 0  # graus

pasta_saida = "Exercicio2.4_output_objects"
os.makedirs(pasta_saida, exist_ok=True)

for nome_arquivo in lista_arquivos:
    imagem = img_as_float(io.imread(nome_arquivo))
    if imagem.shape[-1] == 4:
        imagem = rgba2rgb(imagem)

    imagem_transformada = transformar_imagem_lagrange(imagem, escala=escala, angulo_graus=angulo)
    imagem_para_salvar = img_as_ubyte(np.clip(imagem_transformada, 0, 1))

    nome_base = os.path.splitext(os.path.basename(nome_arquivo))[0]
    caminho_saida = os.path.join(pasta_saida, f"{nome_base}_lagrange.png")
    io.imsave(caminho_saida, imagem_para_salvar)

print("=== Processamento concluído ===")
