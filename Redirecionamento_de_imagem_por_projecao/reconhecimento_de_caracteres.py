import pytesseract
from PIL import Image
import os

# Função para carregar e extrair texto de uma imagem usando Tesseract
def extrair_texto_da_imagem(imagem_path):
    imagem = Image.open(imagem_path)
    texto_extraido = pytesseract.image_to_string(imagem)
    return texto_extraido

# Função para salvar o texto extraído em um arquivo .txt na pasta correta
def salvar_texto_em_arquivo(texto, imagem_path):
    # Obter nome da imagem sem extensão
    nome_arquivo = os.path.splitext(os.path.basename(imagem_path))[0] + '.txt'
    
    # Extrair diretório base do grupo da imagem
    grupo = os.path.dirname(imagem_path)
    pasta_texto = os.path.join('textos_gerados', grupo)

    # Criar diretório se não existir
    os.makedirs(pasta_texto, exist_ok=True)

    # Caminho completo para salvar o texto
    caminho_arquivo = os.path.join(pasta_texto, nome_arquivo)

    with open(caminho_arquivo, 'w', encoding='utf-8') as arquivo:
        arquivo.write(texto)
    print(f'Texto salvo em: {caminho_arquivo}')

# Função para processar uma única imagem
def processar_imagem(imagem_path):
    texto = extrair_texto_da_imagem(imagem_path)
    salvar_texto_em_arquivo(texto, imagem_path)

# Lista de imagens a processar
imagens = [
    'neg_4.png', 'neg_28.png', 'pos_24.png', 'pos_41.png', 'sample1.png', 'sample2.png',
    'corrigidas_projecao_horizontal/corrigida_neg_4.png',
    'corrigidas_projecao_horizontal/corrigida_neg_28.png',
    'corrigidas_projecao_horizontal/corrigida_pos_24.png',
    'corrigidas_projecao_horizontal/corrigida_pos_41.png',
    'corrigidas_projecao_horizontal/corrigida_sample1.png',
    'corrigidas_projecao_horizontal/corrigida_sample2.png',
    'corrigidas_transformada_de_hough/hough_neg_4.png',
    'corrigidas_transformada_de_hough/hough_neg_28.png',
    'corrigidas_transformada_de_hough/hough_pos_24.png',
    'corrigidas_transformada_de_hough/hough_pos_41.png',
    'corrigidas_transformada_de_hough/hough_sample1.png',
    'corrigidas_transformada_de_hough/hough_sample2.png',
]

# Processar todas as imagens
for img in imagens:
    processar_imagem(img)

print('Processamento concluído.')
