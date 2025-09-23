"""
Script para comparar diferentes modelos CLIP no benchmark de retrieval
e salvar os resultados em CSV.
"""

import time
import csv
from datetime import datetime
from main import CLIPRetrievalBenchmark
import os
import argparse

def _prepare_csv(csv_path: str) -> None:
    """Cria diretório/arquivo CSV e escreve o cabeçalho se ainda não existir."""
    os.makedirs(os.path.dirname(csv_path) or '.', exist_ok=True)
    if not os.path.exists(csv_path):
        fieldnames = [
            'model',
            'dataset_id',
            'dataset_split',
            'caption_selection',
            'caption_field',
            'num_samples',
            'num_negatives',
            'metrics_selected',
            'text_to_image_accuracy',
            'recall_at_1',
            'recall_at_3',
            'recall_at_5',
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
        'dataset_id',
        'dataset_split',
        'caption_selection',
        'caption_field',
        'num_samples',
        'num_negatives',
        'metrics_selected',
        'text_to_image_accuracy',
        'recall_at_1',
        'recall_at_3',
        'recall_at_5',
        'image_to_text_accuracy',
        'overall_accuracy',
        'execution_time_sec',
        'error'
    ]
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)


def compare_models(
    save_csv: bool = True,
    csv_path: str | None = None,
    dataset_id: str = "VerboVision/Flickr30k-PT-Framed30k",
    dataset_split: str = "test",
    caption_selection: str = "longest",
    caption_field: str = "captions",
    metrics: list[str] | None = None,
    num_samples: int = 500,
    num_negatives: int = 9,
):
    """Compara diferentes modelos CLIP no benchmark com parâmetros configuráveis"""
    
    # Lista de modelos solicitados
    models = [
        #"../training-clip/models/clip-vit-base-patch16-portuguese-ctx-154-finetuned",
        #"../training-clip/models/clip-vit-base-patch16-portuguese-ctx-308-finetuned",
        "openai/clip-vit-base-patch32",
        "adalbertojunior/clip-H-portuguese",
        "adalbertojunior/clip-vit-base-patch16-portuguese",
        # "google/siglip-so400m-patch14-384",
        "facebook/metaclip-2-worldwide-huge-quickgelu",
    ]
    
    results = {}

    # Define caminho do CSV antes de iniciar o loop e prepara arquivo
    if save_csv:
        if csv_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            csv_path = f"results/benchmark_comparison_{timestamp}.csv"
        _prepare_csv(csv_path)
    
    # Pré-geração de pares (sem carregar modelo)
    print("\nGerando pares de teste uma única vez...")
    # Retrocompatibilidade: tenta usar load_model=False; se não existir no main.py antigo, cai no modo antigo
    try:
        pair_builder = CLIPRetrievalBenchmark(
            model_name=models[0],
            caption_selection=caption_selection,
            dataset_id=dataset_id,
            dataset_split=dataset_split,
            caption_field=caption_field,
            load_model=False,
        )
    except TypeError:
        print("Aviso: CLIPRetrievalBenchmark sem suporte a 'load_model'; gerando pares carregando o modelo.")
        pair_builder = CLIPRetrievalBenchmark(
            model_name=models[0],
            caption_selection=caption_selection,
            dataset_id=dataset_id,
            dataset_split=dataset_split,
            caption_field=caption_field,
        )
    pre_text_to_image_pairs, pre_image_to_text_pairs = ([], [])
    try:
        pre_text_to_image_pairs, pre_image_to_text_pairs = pair_builder.create_retrieval_pairs(num_samples=num_samples, num_negatives=num_negatives)
    except Exception as e:
        print(f"Erro ao gerar pares: {e}")
        raise

    for model_name in models:
        print(f"\n{'='*80}")
        print(f"TESTANDO MODELO: {model_name}")
        print(f"{'='*80}")
        
        try:
            # Inicializa benchmark com modelo específico
            benchmark = CLIPRetrievalBenchmark(
                model_name=model_name,
                caption_selection=caption_selection,
                dataset_id=dataset_id,
                dataset_split=dataset_split,
                caption_field=caption_field,
            )
            
            # Executa benchmark com amostra menor para comparação rápida
            start_time = time.time()
            # Retrocompatibilidade: tenta passar pares; se não suportado, cai para chamada antiga
            try:
                result = benchmark.run_benchmark(
                    num_samples=num_samples,
                    num_negatives=num_negatives,
                    metrics=metrics,
                    text_to_image_pairs=pre_text_to_image_pairs,
                    image_to_text_pairs=pre_image_to_text_pairs,
                )
            except TypeError:
                print("Aviso: run_benchmark sem suporte a pares pré-computados; reutilizando pares via avaliadores diretos.")
                # Fallback: chama avaliadores diretamente e monta o dicionário de resultados
                all_metrics = ["ri2t", "rt2i", "r@1", "r@3", "r@5"]
                sel_metrics = metrics or all_metrics
                compute_t2i = any(m in sel_metrics for m in ["rt2i", "r@1", "r@3", "r@5"])
                compute_i2t = "ri2t" in sel_metrics
                result = {}
                if compute_t2i:
                    t2i_res = benchmark.evaluate_text_to_image(pre_text_to_image_pairs)
                    # Filtragem conforme métricas
                    if "rt2i" not in sel_metrics:
                        t2i_res = {k: v for k, v in t2i_res.items() if k.startswith("recall@")}
                    for rk in ["recall@1", "recall@3", "recall@5"]:
                        if rk == "recall@1" and "r@1" not in sel_metrics and rk in t2i_res:
                            del t2i_res[rk]
                        if rk == "recall@3" and "r@3" not in sel_metrics and rk in t2i_res:
                            del t2i_res[rk]
                        if rk == "recall@5" and "r@5" not in sel_metrics and rk in t2i_res:
                            del t2i_res[rk]
                    result['text_to_image'] = t2i_res
                if compute_i2t:
                    i2t_res = benchmark.evaluate_image_to_text(pre_image_to_text_pairs)
                    result['image_to_text'] = i2t_res
                if compute_t2i and compute_i2t and 'accuracy' in result.get('text_to_image', {}) and 'accuracy' in result.get('image_to_text', {}):
                    result['overall_accuracy'] = (
                        result['text_to_image']['accuracy'] + result['image_to_text']['accuracy']
                    ) / 2
            end_time = time.time()
            
            result['execution_time'] = end_time - start_time
            results[model_name] = result
            
            print(f"\nResultado para {model_name}:")
            if 'text_to_image' in result:
                t2i = result['text_to_image']
                if 'accuracy' in t2i:
                    print(f"  Texto->Imagem (acc): {t2i['accuracy']:.4f}")
                for rk in ['recall@1', 'recall@3', 'recall@5']:
                    if rk in t2i:
                        print(f"  Texto->Imagem ({rk}): {t2i[rk]:.4f}")
            else:
                print("  Texto->Imagem: não calculado")

            if 'image_to_text' in result:
                i2t = result['image_to_text']
                if 'accuracy' in i2t:
                    print(f"  Imagem->Texto (acc): {i2t['accuracy']:.4f}")
            else:
                print("  Imagem->Texto: não calculado")

            if 'overall_accuracy' in result and result['overall_accuracy'] is not None:
                print(f"  Acurácia Geral: {result['overall_accuracy']:.4f}")
            print(f"  Tempo: {result['execution_time']:.2f}s")
            
            # Escreve resultado parcial imediatamente
            if save_csv:
                t2i = result.get('text_to_image') or {}
                i2t = result.get('image_to_text') or {}
                _append_row(csv_path, {
                    'model': model_name,
                    'dataset_id': dataset_id,
                    'dataset_split': dataset_split,
                    'caption_selection': caption_selection,
                    'caption_field': caption_field,
                    'num_samples': num_samples,
                    'num_negatives': num_negatives,
                    'metrics_selected': ' '.join(metrics or ["ri2t", "rt2i", "r@1", "r@3", "r@5"]),
                    'text_to_image_accuracy': t2i.get('accuracy'),
                    'recall_at_1': t2i.get('recall@1'),
                    'recall_at_3': t2i.get('recall@3'),
                    'recall_at_5': t2i.get('recall@5'),
                    'image_to_text_accuracy': i2t.get('accuracy'),
                    'overall_accuracy': result.get('overall_accuracy'),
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
                    'dataset_id': dataset_id,
                    'dataset_split': dataset_split,
                    'caption_selection': caption_selection,
                    'caption_field': caption_field,
                    'num_samples': num_samples,
                    'num_negatives': num_negatives,
                    'metrics_selected': ' '.join(metrics or ["ri2t", "rt2i", "r@1", "r@3", "r@5"]),
                    'text_to_image_accuracy': None,
                    'recall_at_1': None,
                    'recall_at_3': None,
                    'recall_at_5': None,
                    'image_to_text_accuracy': None,
                    'overall_accuracy': None,
                    'execution_time_sec': None,
                    'error': str(e),
                })
    
    # Exibe resumo comparativo (colunas dinâmicas conforme métricas calculadas)
    print(f"\n{'='*80}")
    print("RESUMO COMPARATIVO")
    print(f"{'='*80}")

    # Determina colunas a exibir
    show_t2i_acc = any('text_to_image' in r and 'accuracy' in r['text_to_image'] for r in results.values() if isinstance(r, dict))
    show_i2t_acc = any('image_to_text' in r and 'accuracy' in r['image_to_text'] for r in results.values() if isinstance(r, dict))
    show_overall = any('overall_accuracy' in r and r['overall_accuracy'] is not None for r in results.values() if isinstance(r, dict))
    show_r1 = any('text_to_image' in r and 'recall@1' in r['text_to_image'] for r in results.values() if isinstance(r, dict))
    show_r3 = any('text_to_image' in r and 'recall@3' in r['text_to_image'] for r in results.values() if isinstance(r, dict))
    show_r5 = any('text_to_image' in r and 'recall@5' in r['text_to_image'] for r in results.values() if isinstance(r, dict))

    headers = ["Modelo"]
    if show_t2i_acc:
        headers.append("T->I")
    if show_r1:
        headers.append("R@1")
    if show_r3:
        headers.append("R@3")
    if show_r5:
        headers.append("R@5")
    if show_i2t_acc:
        headers.append("I->T")
    if show_overall:
        headers.append("Geral")
    headers.append("Tempo")

    # Larguras
    col_widths = {"Modelo": 40, "T->I": 8, "I->T": 8, "Geral": 8, "Tempo": 10, "R@1": 8, "R@3": 8, "R@5": 8}
    header_line = " ".join(h.ljust(col_widths[h]) for h in headers)
    print(header_line)
    print("-" * len(header_line))

    rows = []
    for model_name, result in results.items():
        # Trunca nome do modelo se necessário para manter alinhamento
        model_display = model_name
        if len(model_display) > col_widths['Modelo']:
            model_display = model_display[:col_widths['Modelo'] - 1] + '…'

        if 'error' in result:
            values = [model_display.ljust(col_widths['Modelo'])]
            for h in headers[1:]:
                values.append("ERRO".ljust(col_widths[h]))
            print(" ".join(values))
            rows.append({
                'model': model_name,
                'text_to_image_accuracy': None,
                'image_to_text_accuracy': None,
                'overall_accuracy': None,
                'execution_time_sec': None,
                'error': result['error'],
            })
        else:
            t2i = result.get('text_to_image', {}) or {}
            i2t = result.get('image_to_text', {}) or {}
            overall = result.get('overall_accuracy')
            values = [model_display.ljust(col_widths['Modelo'])]
            if show_t2i_acc:
                v = t2i.get('accuracy')
                values.append((f"{v:.4f}" if v is not None else "-").ljust(col_widths['T->I']))
            if show_r1:
                v = t2i.get('recall@1')
                values.append((f"{v:.4f}" if v is not None else "-").ljust(col_widths['R@1']))
            if show_r3:
                v = t2i.get('recall@3')
                values.append((f"{v:.4f}" if v is not None else "-").ljust(col_widths['R@3']))
            if show_r5:
                v = t2i.get('recall@5')
                values.append((f"{v:.4f}" if v is not None else "-").ljust(col_widths['R@5']))
            if show_i2t_acc:
                v = i2t.get('accuracy')
                values.append((f"{v:.4f}" if v is not None else "-").ljust(col_widths['I->T']))
            if show_overall:
                values.append((f"{overall:.4f}" if overall is not None else "-").ljust(col_widths['Geral']))
            values.append((f"{result['execution_time']:.2f}s").ljust(col_widths['Tempo']))
            print(" ".join(values))
            rows.append({
                'model': model_name,
                'text_to_image_accuracy': t2i.get('accuracy'),
                'image_to_text_accuracy': i2t.get('accuracy'),
                'overall_accuracy': overall,
                'execution_time_sec': result['execution_time'],
                'error': None,
            })
    
    # Já salvamos incrementalmente; ainda assim, informa o caminho final
    if save_csv and csv_path:
        print(f"\nResultados incrementais salvos em: {csv_path}")
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Comparar modelos CLIP no benchmark")
    parser.add_argument('--dataset-id', type=str, default="VerboVision/Flickr30k-PT-Framed30k")
    parser.add_argument('--dataset-split', type=str, default="test")
    parser.add_argument('--caption-selection', type=str, choices=['longest', 'shortest'], default='longest')
    parser.add_argument('--caption-field', type=str, default='captions')
    parser.add_argument('--metrics', nargs='*', default=["ri2t", "rt2i", "r@1", "r@3", "r@5"], help="Métricas: ri2t rt2i r@1 r@3 r@5")
    parser.add_argument('--num-samples', type=int, default=500)
    parser.add_argument('--num-negatives', type=int, default=9)
    parser.add_argument('--save-csv', action='store_true', default=True)
    parser.add_argument('--csv-path', type=str, default=None)
    args = parser.parse_args()

    results = compare_models(
        save_csv=args.save_csv,
        csv_path=args.csv_path,
        dataset_id=args.dataset_id,
        dataset_split=args.dataset_split,
        caption_selection=args.caption_selection,
        caption_field=args.caption_field,
        metrics=args.metrics,
        num_samples=args.num_samples,
        num_negatives=args.num_negatives,
    )
