import matplotlib.pyplot as plt
from skimage import io, color, measure, morphology
from skimage.segmentation import clear_border
from skimage.morphology import footprint_rectangle
import os

# Criar pasta de saída se não existir (apenas para imagens)
pasta_saida = 'Exercicio1_output_objects'
os.makedirs(pasta_saida, exist_ok=True)

def processar_imagem(caminho_imagem, prefixo_saida):
    print(f"\nProcessando imagem: {caminho_imagem}")
    
    # 1. Ler a imagem colorida
    imagem_colorida = io.imread(caminho_imagem)
    
    # 2. Converter para níveis de cinza
    imagem_cinza = color.rgb2gray(imagem_colorida)
    
    # 3. Criar uma máscara binária
    limiar_branco = 0.95
    mascara_fundo = imagem_cinza > limiar_branco
    mascara_objetos = ~mascara_fundo
    
    # Remover pequenos objetos e limpar bordas
    objetos_limpos = morphology.remove_small_objects(mascara_objetos, min_size=100)
    objetos_limpos = clear_border(objetos_limpos)
    binario_final = ~objetos_limpos
    
    # Dilatar os objetos para detectar bordas
    dilatado = morphology.dilation(binario_final, footprint_rectangle((3, 3)))
    bordas = dilatado & (~binario_final)
    bordas = ~bordas
    
    # Salvar imagem das bordas
    plt.figure(figsize=(6, 6))
    plt.imshow(bordas, cmap='gray')
    plt.axis('off')
    plt.savefig(f'{pasta_saida}/{prefixo_saida}_bordas.png', bbox_inches='tight', pad_inches=0)
    plt.close()
    
    # 4. Rotular regiões conectadas
    imagem_rotulada = measure.label(~binario_final)
    regioes = measure.regionprops(imagem_rotulada)
    
    # 5. Criar imagem com centróides e contornos
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(imagem_colorida)
    
    for i, regiao in enumerate(regioes):
        # Centróide
        y, x = regiao.centroid
        ax.plot(x, y, 'r.', markersize=5)
        ax.text(x + 5, y, f'{i+1}', color='yellow', fontsize=8)
        
        # Contorno da região
        for coords in regiao.coords:
            imagem_colorida[coords[0], coords[1]] = [255, 0, 0]  # vermelho
    
    ax.set_title("Objetos com Centróides e Contornos")
    ax.axis('off')
    plt.savefig(f'{pasta_saida}/{prefixo_saida}_contornos.png', bbox_inches='tight', pad_inches=0)
    plt.close()
    
    # 6. Imprimir propriedades no console
    print(f"\nTotal de objetos detectados: {len(regioes)}")
    print("Propriedades dos Objetos Detectados:\n")
    for i, regiao in enumerate(regioes):
        print(f"Objeto {i+1}:")
        print(f"  - Centróide: ({regiao.centroid[0]:.2f}, {regiao.centroid[1]:.2f})")
        print(f"  - Área: {regiao.area}")
        print(f"  - Perímetro: {regiao.perimeter:.2f}")
        print(f"  - Excentricidade: {regiao.eccentricity:.4f}")
        print(f"  - Solidez: {regiao.solidity:.4f}")
        print()

    # Classificar objetos por tamanho
    pequenos = 0
    medios = 0
    grandes = 0
    
    for regiao in regioes:
        if regiao.area < 1500:
            pequenos += 1
        elif 1500 <= regiao.area < 3000:
            medios += 1
        else:
            grandes += 1
    
    # Salvar histograma de categorias (como imagem)
    categorias = ['Pequeno', 'Médio', 'Grande']
    quantidades = [pequenos, medios, grandes]
    
    plt.figure(figsize=(8, 6))
    plt.bar(categorias, quantidades, color=['blue', 'orange', 'green'])
    plt.xlabel('Categorias de Objetos')
    plt.ylabel('Quantidade')
    plt.title('Distribuição de Objetos por Tamanho')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.savefig(f'{pasta_saida}/{prefixo_saida}_distribuicao.png')
    plt.close()
    
    # Imprimir classificação no console
    print("\nResumo da Quantidade de Objetos:")
    print(f"Pequenos: {pequenos}")
    print(f"Médios: {medios}")
    print(f"Grandes: {grandes}")

# Processar as três imagens
processar_imagem('objetos1.png', 'objetos1')
processar_imagem('objetos2.png', 'objetos2')
processar_imagem('objetos3.png', 'objetos3')

print("\nProcessamento concluído! Imagens salvas na pasta 'Exercicio1_output_objects'")