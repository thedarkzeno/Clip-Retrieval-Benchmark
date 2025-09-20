# Benchmark de Retrieval para Modelos CLIP-like

Este benchmark avalia a capacidade de modelos CLIP de realizar retrieval bidirecional entre imagens e textos usando o dataset VerboVision/Flickr30k-PT-Framed30k.

## Funcionalidades

- **Retrieval Texto→Imagem**: Dada uma legenda, encontra a imagem correspondente
- **Retrieval Imagem→Texto**: Dada uma imagem, encontra a legenda correspondente
- **Avaliação com exemplos negativos**: Cada teste inclui 9 exemplos negativos aleatórios
- **Comparação de modelos**: Testa diferentes arquiteturas CLIP
- **Salvamento de resultados**: Persiste resultados para análise posterior

## Instalação

```bash
pip install -r requirements.txt
```

## Uso Básico

### Executar benchmark com modelo padrão

```bash
python main.py
```

### Executar benchmark com modelo específico

```python
from main import CLIPRetrievalBenchmark

# Inicializa com modelo específico
benchmark = CLIPRetrievalBenchmark("openai/clip-vit-large-patch14")

# Executa benchmark
results = benchmark.run_benchmark(num_samples=1000, num_negatives=9)
print(f"Acurácia geral: {results['overall_accuracy']:.4f}")
```

### Comparar múltiplos modelos

```bash
python compare_models.py
```

## Estrutura do Código

### `main.py`
- Classe `CLIPRetrievalBenchmark`: Implementação principal do benchmark
- Métodos de codificação de imagens e textos
- Criação de pares de teste com exemplos positivos e negativos
- Avaliação de retrieval bidirecional

### `compare_models.py`
- Script para comparar diferentes modelos CLIP
- Testa modelos: ViT-B/32, ViT-B/16, ViT-L/14, ViT-L/14-336
- Gera tabela comparativa de resultados

### `save_results.py`
- Utilitários para salvar e carregar resultados
- Suporte a formatos JSON e Pickle
- Funções para comparar resultados salvos

## Métricas de Avaliação

- **Acurácia Texto→Imagem**: Porcentagem de legendas que encontram a imagem correta
- **Acurácia Imagem→Texto**: Porcentagem de imagens que encontram a legenda correta
- **Acurácia Geral**: Média das duas métricas anteriores

## Configuração

### Parâmetros do Benchmark

- `num_samples`: Número de amostras para teste (padrão: 1000)
- `num_negatives`: Número de exemplos negativos por amostra (padrão: 9)
- `model_name`: Nome do modelo CLIP a ser usado

### Modelos Suportados

- `openai/clip-vit-base-patch32`
- `openai/clip-vit-base-patch16`
- `openai/clip-vit-large-patch14`
- `openai/clip-vit-large-patch14-336`

## Exemplo de Saída

```
============================================================
RESULTADOS DO BENCHMARK DE RETRIEVAL
============================================================
Modelo: openai/clip-vit-base-patch32
Tempo total: 45.32 segundos
Amostras testadas: 1000
Negativos por amostra: 9

Texto -> Imagem:
  Acurácia: 0.8230 (823/1000)

Imagem -> Texto:
  Acurácia: 0.7890 (789/1000)

Acurácia Geral: 0.8060
============================================================
```

## Salvamento de Resultados

```python
from save_results import save_results, load_results

# Salvar resultados
save_results(results, 'meu_benchmark.json')

# Carregar resultados
results = load_results('results/meu_benchmark.json')

# Listar resultados salvos
from save_results import list_saved_results
list_saved_results()
```

## Requisitos do Sistema

- Python 3.7+
- PyTorch 1.9+
- Transformers 4.20+
- CUDA (recomendado para GPU)

## Dataset

O benchmark utiliza o dataset **VerboVision/Flickr30k-PT-Framed30k** que contém:
- Imagens do Flickr30k
- Legendas em português
- Múltiplas legendas por imagem (coluna 'captions')

## Limitações

- O benchmark usa apenas o conjunto de treino do dataset
- Exemplos negativos são selecionados aleatoriamente
- Não considera similaridade semântica entre exemplos negativos
- Focado em retrieval exato (não ranking)

## Contribuições

Para melhorar o benchmark:
1. Adicionar métricas de ranking (MRR, NDCG)
2. Implementar seleção mais inteligente de exemplos negativos
3. Adicionar suporte a outros datasets
4. Incluir análise de casos de erro
