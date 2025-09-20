"""
Script para salvar e carregar resultados do benchmark
"""

import json
import pickle
from datetime import datetime
from typing import Dict, Any
import os

def save_results(results: Dict[str, Any], filename: str = None, format: str = 'json'):
    """
    Salva resultados do benchmark em arquivo
    
    Args:
        results: Dicionário com resultados do benchmark
        filename: Nome do arquivo (opcional, gera automaticamente se não fornecido)
        format: Formato de saída ('json' ou 'pickle')
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"benchmark_results_{timestamp}.{format}"
    
    # Cria diretório results se não existir
    os.makedirs("results", exist_ok=True)
    filepath = os.path.join("results", filename)
    
    if format == 'json':
        # Converte tensors para listas para serialização JSON
        json_results = convert_tensors_to_lists(results)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(json_results, f, indent=2, ensure_ascii=False)
    elif format == 'pickle':
        with open(filepath, 'wb') as f:
            pickle.dump(results, f)
    else:
        raise ValueError("Formato deve ser 'json' ou 'pickle'")
    
    print(f"Resultados salvos em: {filepath}")
    return filepath

def load_results(filepath: str, format: str = None):
    """
    Carrega resultados do benchmark de arquivo
    
    Args:
        filepath: Caminho para o arquivo
        format: Formato do arquivo (inferido automaticamente se None)
    
    Returns:
        Dicionário com resultados carregados
    """
    if format is None:
        format = filepath.split('.')[-1]
    
    if format == 'json':
        with open(filepath, 'r', encoding='utf-8') as f:
            results = json.load(f)
    elif format == 'pickle':
        with open(filepath, 'rb') as f:
            results = pickle.load(f)
    else:
        raise ValueError("Formato deve ser 'json' ou 'pickle'")
    
    print(f"Resultados carregados de: {filepath}")
    return results

def convert_tensors_to_lists(obj):
    """Converte tensors PyTorch para listas para serialização JSON"""
    import torch
    
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_tensors_to_lists(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_tensors_to_lists(item) for item in obj]
    else:
        return obj

def list_saved_results():
    """Lista todos os arquivos de resultados salvos"""
    results_dir = "results"
    if not os.path.exists(results_dir):
        print("Diretório 'results' não encontrado.")
        return []
    
    files = os.listdir(results_dir)
    result_files = [f for f in files if f.startswith('benchmark_results_')]
    
    if not result_files:
        print("Nenhum arquivo de resultados encontrado.")
        return []
    
    print("Arquivos de resultados encontrados:")
    for i, filename in enumerate(sorted(result_files, reverse=True), 1):
        filepath = os.path.join(results_dir, filename)
        size = os.path.getsize(filepath)
        mtime = os.path.getmtime(filepath)
        mtime_str = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
        print(f"  {i}. {filename} ({size} bytes, {mtime_str})")
    
    return result_files

def compare_saved_results(filepaths: list):
    """
    Compara resultados salvos de diferentes execuções
    
    Args:
        filepaths: Lista de caminhos para arquivos de resultados
    """
    print(f"\n{'='*80}")
    print("COMPARAÇÃO DE RESULTADOS SALVOS")
    print(f"{'='*80}")
    
    results = []
    for filepath in filepaths:
        try:
            result = load_results(filepath)
            results.append((filepath, result))
        except Exception as e:
            print(f"Erro ao carregar {filepath}: {e}")
    
    if not results:
        print("Nenhum resultado válido encontrado.")
        return
    
    # Exibe tabela comparativa
    print(f"\n{'Arquivo':<30} {'Modelo':<30} {'T->I':<8} {'I->T':<8} {'Geral':<8}")
    print("-" * 80)
    
    for filepath, result in results:
        filename = os.path.basename(filepath)
        model_name = result.get('model_name', 'N/A')
        
        if 'text_to_image' in result and 'image_to_text' in result:
            t2i_acc = result['text_to_image']['accuracy']
            i2t_acc = result['image_to_text']['accuracy']
            overall_acc = result.get('overall_accuracy', (t2i_acc + i2t_acc) / 2)
            
            print(f"{filename:<30} {model_name:<30} "
                  f"{t2i_acc:.4f}  {i2t_acc:.4f}  {overall_acc:.4f}")
        else:
            print(f"{filename:<30} {model_name:<30} {'ERRO':<8} {'ERRO':<8} {'ERRO':<8}")

if __name__ == "__main__":
    # Exemplo de uso
    print("Script de gerenciamento de resultados do benchmark")
    print("1. Listar resultados salvos")
    list_saved_results()
    
    print("\n2. Para salvar resultados de uma execução:")
    print("   from save_results import save_results")
    print("   save_results(results, 'meu_resultado.json')")
    
    print("\n3. Para carregar resultados:")
    print("   from save_results import load_results")
    print("   results = load_results('results/benchmark_results_20231201_143022.json')")
