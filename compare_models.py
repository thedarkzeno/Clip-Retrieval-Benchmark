"""
Script para comparar diferentes modelos CLIP no benchmark de retrieval
e salvar os resultados em CSV.
"""

import time
import csv
from datetime import datetime
from main import CLIPRetrievalBenchmark
import os

def _prepare_csv(csv_path: str) -> None:
    """Cria diretório/arquivo CSV e escreve o cabeçalho se ainda não existir."""
    os.makedirs(os.path.dirname(csv_path) or '.', exist_ok=True)
    if not os.path.exists(csv_path):
        fieldnames = [
            'model',
            'text_to_image_accuracy',
            'image_to_text_accuracy',
            'overall_accuracy',
            'execution_time_sec',
            'error'
        ]
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()


def _append_row(csv_path: str, row: dict) -> None:
    """Acrescenta uma linha ao CSV imediatamente."""
    fieldnames = [
        'model',
        'text_to_image_accuracy',
        'image_to_text_accuracy',
        'overall_accuracy',
        'execution_time_sec',
        'error'
    ]
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)


def compare_models(save_csv: bool = True, csv_path: str | None = None):
    """Compara diferentes modelos CLIP no benchmark"""
    
    # Lista de modelos solicitados
    models = [
        "../training-clip/models/clip-vit-base-patch16-portuguese-ctx-154-finetuned",
        "../training-clip/models/clip-vit-base-patch16-portuguese-ctx-308-finetuned",
        # "openai/clip-vit-base-patch32",
        # "adalbertojunior/clip-H-portuguese",
        "adalbertojunior/clip-vit-base-patch16-portuguese",
        # "google/siglip-so400m-patch14-384",
        # "facebook/metaclip-2-worldwide-huge-quickgelu",
    ]
    
    results = {}

    # Define caminho do CSV antes de iniciar o loop e prepara arquivo
    if save_csv:
        if csv_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            csv_path = f"results/benchmark_comparison_{timestamp}.csv"
        _prepare_csv(csv_path)
    
    for model_name in models:
        print(f"\n{'='*80}")
        print(f"TESTANDO MODELO: {model_name}")
        print(f"{'='*80}")
        
        try:
            # Inicializa benchmark com modelo específico
            benchmark = CLIPRetrievalBenchmark(model_name=model_name)
            
            # Executa benchmark com amostra menor para comparação rápida
            start_time = time.time()
            result = benchmark.run_benchmark(num_samples=500, num_negatives=9)
            end_time = time.time()
            
            result['execution_time'] = end_time - start_time
            results[model_name] = result
            
            print(f"\nResultado para {model_name}:")
            print(f"  Texto->Imagem: {result['text_to_image']['accuracy']:.4f}")
            print(f"  Imagem->Texto: {result['image_to_text']['accuracy']:.4f}")
            print(f"  Acurácia Geral: {result['overall_accuracy']:.4f}")
            print(f"  Tempo: {result['execution_time']:.2f}s")
            
            # Escreve resultado parcial imediatamente
            if save_csv:
                _append_row(csv_path, {
                    'model': model_name,
                    'text_to_image_accuracy': result['text_to_image']['accuracy'],
                    'image_to_text_accuracy': result['image_to_text']['accuracy'],
                    'overall_accuracy': result['overall_accuracy'],
                    'execution_time_sec': result['execution_time'],
                    'error': None,
                })

        except Exception as e:
            print(f"Erro ao testar {model_name}: {str(e)}")
            results[model_name] = {'error': str(e)}
            # Escreve erro imediatamente
            if save_csv:
                _append_row(csv_path, {
                    'model': model_name,
                    'text_to_image_accuracy': None,
                    'image_to_text_accuracy': None,
                    'overall_accuracy': None,
                    'execution_time_sec': None,
                    'error': str(e),
                })
    
    # Exibe resumo comparativo
    print(f"\n{'='*80}")
    print("RESUMO COMPARATIVO")
    print(f"{'='*80}")
    
    print(f"{'Modelo':<40} {'T->I':<8} {'I->T':<8} {'Geral':<8} {'Tempo':<8}")
    print("-" * 80)
    
    rows = []
    for model_name, result in results.items():
        if 'error' in result:
            print(f"{model_name:<40} {'ERRO':<8} {'ERRO':<8} {'ERRO':<8} {'ERRO':<8}")
            rows.append({
                'model': model_name,
                'text_to_image_accuracy': None,
                'image_to_text_accuracy': None,
                'overall_accuracy': None,
                'execution_time_sec': None,
                'error': result['error'],
            })
        else:
            print(f"{model_name:<40} "
                  f"{result['text_to_image']['accuracy']:.4f}  "
                  f"{result['image_to_text']['accuracy']:.4f}  "
                  f"{result['overall_accuracy']:.4f}  "
                  f"{result['execution_time']:.2f}s")
            rows.append({
                'model': model_name,
                'text_to_image_accuracy': result['text_to_image']['accuracy'],
                'image_to_text_accuracy': result['image_to_text']['accuracy'],
                'overall_accuracy': result['overall_accuracy'],
                'execution_time_sec': result['execution_time'],
                'error': None,
            })
    
    # Já salvamos incrementalmente; ainda assim, informa o caminho final
    if save_csv and csv_path:
        print(f"\nResultados incrementais salvos em: {csv_path}")
    
    return results

if __name__ == "__main__":
    results = compare_models(save_csv=True)
