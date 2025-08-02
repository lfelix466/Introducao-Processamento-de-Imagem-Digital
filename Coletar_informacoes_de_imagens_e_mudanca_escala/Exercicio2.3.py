import os
import numpy as np
from skimage import io, img_as_float, img_as_ubyte
from skimage.color import rgba2rgb

def P(t):
    """Função indicadora P(t), conforme definição da imagem"""
    return t if t > 0 else 0

def R(s):
    """Função B-spline cúbica R(s), conforme equação da imagem"""
    return (1/6) * (
        P(s + 2)**3
        - 4 * P(s + 1)**3
        + 6 * P(s)**3
        - 4 * P(s - 1)**3
    )

def interpolacao_bicubica(imagem, x, y):
    """Aplica interpolação bicúbica na coordenada (x, y) sobre a imagem"""
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    dx = x - x0
    dy = y - y0

    if imagem.ndim == 3:
        resultado = np.zeros(3)  # Para imagens RGB
    else:
        resultado = 0.0

    for m in range(-1, 3):
        for n in range(-1, 3):
            xm = x0 + m
            yn = y0 + n
            if 0 <= xm < imagem.shape[1] and 0 <= yn < imagem.shape[0]:
                peso = R(m - dx) * R(n - dy)
                resultado += imagem[yn, xm] * peso

    return resultado

def transformar_imagem_bicubica(imagem, escala=1.0, angulo=0.0):
    angulo_rad = np.deg2rad(angulo)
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

    if imagem.ndim == 3:
        imagem_saida = np.zeros((altura_saida, largura_saida, imagem.shape[2]))
    else:
        imagem_saida = np.zeros((altura_saida, largura_saida))

    centro_entrada = np.array([imagem.shape[1] / 2, imagem.shape[0] / 2])
    centro_saida = np.array([largura_saida / 2, altura_saida / 2])

    for y_saida in range(altura_saida):
        for x_saida in range(largura_saida):
            coord_saida = np.array([x_saida, y_saida]) - centro_saida
            coord_escalada = coord_saida / escala
            coord_entrada = matriz_rotacao @ coord_escalada + centro_entrada
            x_entrada, y_entrada = coord_entrada
            imagem_saida[y_saida, x_saida] = interpolacao_bicubica(imagem, x_entrada, y_entrada)

    return imagem_saida

# === Início do processamento ===
print("=== Início do processamento ===")

nomes_arquivos = ["objetos1.png", "objetos2.png", "objetos3.png",  "watch.png"]
escala = 0.5
angulo = 0  # graus

pasta_saida = "Exercicio2.3_output_objects"
os.makedirs(pasta_saida, exist_ok=True)

for nome_arquivo in nomes_arquivos:
    imagem = img_as_float(io.imread(nome_arquivo))

    if imagem.shape[-1] == 4:
        imagem = rgba2rgb(imagem)

    imagem_transformada = transformar_imagem_bicubica(imagem, escala=escala, angulo=angulo)

    # Corrige possíveis valores fora do intervalo [0, 1]
    imagem_transformada = np.clip(imagem_transformada, 0.0, 1.0)
    imagem_para_salvar = img_as_ubyte(imagem_transformada)

    nome_base = os.path.splitext(os.path.basename(nome_arquivo))[0]
    caminho_saida = os.path.join(pasta_saida, f"{nome_base}.png")
    io.imsave(caminho_saida, imagem_para_salvar)

print("=== Processamento concluído ===")