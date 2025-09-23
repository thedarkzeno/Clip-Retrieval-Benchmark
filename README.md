# Benchmark de Retrieval para Modelos CLIP-like

Este benchmark avalia a capacidade de modelos CLIP de realizar retrieval bidirecional entre imagens e textos. Por padrão usa o dataset `VerboVision/Flickr30k-PT-Framed30k`, mas você pode configurar o dataset e o split via CLI.

## Funcionalidades

- **Retrieval Texto→Imagem (rt2i)**: Dada uma legenda, encontra a imagem correspondente
- **Retrieval Imagem→Texto (ri2t)**: Dada uma imagem, encontra a legenda correspondente
- **Recall@K (K=1,3,5)**: No fluxo Texto→Imagem, mede se a imagem correta aparece entre os K primeiros
- **Avaliação com negativos configuráveis**: `--num-negatives` define quantos distratores por query
- **Dataset e split configuráveis**: `--dataset-id` e `--dataset-split`
- **Campo de captions configurável**: `--caption-field` (ex.: `captions`)
- **Política de seleção de legenda**: `--caption-selection {longest,shortest}` (escolhe a maior ou menor caption por item)
- **Seleção de métricas**: `--metrics` permite escolher quais métricas calcular (ri2t, rt2i, r@1, r@3, r@5)
- **Comparação de modelos**: Testa diferentes arquiteturas CLIP e reusa os mesmos pares para todos os modelos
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

### Executar benchmark com modelo específico (via Python)

```python
from main import CLIPRetrievalBenchmark

# Inicializa com modelo específico
benchmark = CLIPRetrievalBenchmark("openai/clip-vit-large-patch14")

# Executa benchmark
results = benchmark.run_benchmark(num_samples=1000, num_negatives=9)
print(f"Acurácia geral: {results.get('overall_accuracy', None)}")
```

### CLI com parâmetros principais

```bash
# Dataset e split
python main.py --dataset-id VerboVision/Flickr30k-PT-Framed30k --dataset-split test

# Seleção de caption (maior/menor)
python main.py --caption-selection longest   # ou --caption-selection shortest

# Campo de captions
python main.py --caption-field captions

# Seleção de métricas (todas por padrão)
python main.py --metrics rt2i r@1 r@3 r@5 ri2t

# Amostras e negativos
python main.py --num-samples 500 --num-negatives 49
```

### Comparar múltiplos modelos

```bash
python compare_models.py

# Exemplos com parâmetros (dataset, split, seleção de caption, métricas, etc.)
python compare_models.py \
  --dataset-id VerboVision/Flickr30k-PT-Framed30k \
  --dataset-split test \
  --caption-selection longest \
  --caption-field captions \
  --metrics rt2i r@1 r@3 r@5 ri2t \
  --num-samples 500 \
  --num-negatives 49 \
  --save-csv --csv-path results/benchmark_comparison_custom.csv
```

## Estrutura do Código

### `main.py`
- Classe `CLIPRetrievalBenchmark`: Implementação principal do benchmark
- Métodos de codificação de imagens e textos
- Criação de pares de teste com exemplos positivos e negativos
- Avaliação de retrieval bidirecional (rt2i, ri2t) e Recall@K (1,3,5)
- Parâmetros configuráveis via CLI: `--dataset-id`, `--dataset-split`, `--caption-selection`, `--caption-field`, `--metrics`, `--num-samples`, `--num-negatives`

### `compare_models.py`
- Script para comparar diferentes modelos CLIP
- Reutiliza os mesmos pares de teste para todos os modelos (consistência e performance)
- Tabela comparativa imprime dinamicamente: T->I (acc), R@1, R@3, R@5, I->T (acc), Geral e Tempo
- Parâmetros equivalentes aos do `main.py`, além de `--save-csv` e `--csv-path`

### `save_results.py`
- Utilitários para salvar e carregar resultados
- Suporte a formatos JSON e Pickle
- Funções para comparar resultados salvos

## Métricas de Avaliação

- **Acurácia Texto→Imagem (rt2i)**: Porcentagem de legendas que encontram a imagem correta (Top-1)
- **Recall@K (K=1,3,5)**: Proporção de queries em que a imagem correta está entre os K mais similares
- **Acurácia Imagem→Texto (ri2t)**: Porcentagem de imagens que encontram a legenda correta (Top-1)
- **Acurácia Geral**: Média de rt2i e ri2t (quando ambas são calculadas)

## Configuração

### Parâmetros do Benchmark (CLI)

- `--dataset-id` (str): ID do dataset no Hugging Face Hub (padrão: `VerboVision/Flickr30k-PT-Framed30k`)
- `--dataset-split` (str): Split do dataset (padrão: `test`)
- `--caption-field` (str): Campo que contém as captions (padrão: `captions`)
- `--caption-selection` (longest|shortest): Política para escolher a legenda por item (padrão: `longest`)
- `--metrics` (lista): Quais métricas calcular (padrão: `ri2t rt2i r@1 r@3 r@5`)
- `--num-samples` (int): Número de amostras para teste (padrão: `1000` no `main.py`, `500` no `compare_models.py`)
- `--num-negatives` (int): Número de negativos por amostra (padrão: `9`)

Observação: em cenários reais com galerias grandes, valores maiores de `--num-negatives` tornam o teste mais difícil e reduzem a baseline randômica. Ex.: com 49 negativos (50 candidatos), a chance aleatória de Top-1 é 2%.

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
Negativos por amostra: 49

Texto -> Imagem:
  Acurácia: 0.4123 (412/1000)
  recall@1: 0.6120
  recall@3: 0.7540
  recall@5: 0.8210

Imagem -> Texto:
  Acurácia: 0.3980 (398/1000)

Acurácia Geral: 0.4051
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
