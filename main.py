import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoProcessor, AutoModel
from PIL import Image
import random
from typing import List, Tuple, Dict, Optional
import time
from tqdm import tqdm
import argparse

class CLIPRetrievalBenchmark:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", caption_selection: str = "longest", dataset_id: str = "VerboVision/Flickr30k-PT-Framed30k", dataset_split: str = "test", caption_field: str = "captions", load_model: bool = True):
        """
        Inicializa o benchmark de retrieval para modelos CLIP-like
        
        Args:
            model_name: Nome do modelo CLIP a ser usado
            caption_selection: Política para escolher a legenda quando houver várias por imagem
            dataset_id: ID do dataset no HuggingFace Hub
            dataset_split: Split do dataset a ser usado (ex.: train/validation/test)
            caption_field: Nome do campo no dataset que contém as captions
            load_model: Se False, não carrega o modelo/processor (útil para apenas gerar pares)
        """
        self.model_name = model_name
        if caption_selection not in {"longest", "shortest"}:
            raise ValueError("caption_selection deve ser 'longest' ou 'shortest'")
        self.caption_selection = caption_selection
        self.dataset_id = dataset_id
        self.dataset_split = dataset_split
        self.caption_field = caption_field
        # Carrega modelo e processor de forma genérica para suportar CLIP/SigLIP/M-CLIP/MetaCLIP
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if load_model:
            self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
            self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.bfloat16)
            self.model.to(self.device)
        else:
            self.processor = None
            self.model = None
        
        # Carrega o dataset
        print(f"Carregando dataset {self.dataset_id}...")
        self.dataset = load_dataset(self.dataset_id)
        if self.dataset_split not in self.dataset:
            raise ValueError(f"Split '{self.dataset_split}' não encontrado no dataset {self.dataset_id}. Splits disponíveis: {list(self.dataset.keys())}")
        self.train_data = self.dataset[self.dataset_split]
        # valida existência do campo de captions
        if len(self.train_data) == 0:
            raise ValueError("Split selecionado está vazio.")
        sample_keys = self.train_data.column_names if hasattr(self.train_data, 'column_names') else list(self.train_data[0].keys())
        if self.caption_field not in sample_keys:
            raise ValueError(f"Campo de captions '{self.caption_field}' não encontrado no split. Campos disponíveis: {sample_keys}")
        print(f"Dataset carregado com {len(self.train_data)} exemplos (split: {self.dataset_split})")
        
    def encode_images(self, images: List[Image.Image]) -> torch.Tensor:
        """Codifica uma lista de imagens usando o modelo carregado (CLIP-like)."""
        inputs = self.processor(images=images, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            # Prefer get_image_features se existir
            if hasattr(self.model, "get_image_features"):
                image_features = self.model.get_image_features(**inputs)
            else:
                outputs = self.model(**inputs)
                # Tenta campos comuns
                if hasattr(outputs, "image_embeds"):
                    image_features = outputs.image_embeds
                elif isinstance(outputs, (tuple, list)):
                    image_features = outputs[0]
                else:
                    # fallback: projeta último hidden state médio se disponível
                    hidden = getattr(outputs, "last_hidden_state", None)
                    if hidden is None:
                        raise RuntimeError("Não foi possível extrair embeddings de imagem do modelo.")
                    image_features = hidden.mean(dim=1)

            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        return image_features
    
    def encode_texts(self, texts: List[str]) -> torch.Tensor:
        """Codifica uma lista de textos usando o modelo carregado (CLIP-like)."""
        # Alguns processors usam a chave 'text', outros 'inputs'
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            if hasattr(self.model, "get_text_features"):
                text_features = self.model.get_text_features(**inputs)
            else:
                outputs = self.model(**inputs)
                if hasattr(outputs, "text_embeds"):
                    text_features = outputs.text_embeds
                elif isinstance(outputs, (tuple, list)):
                    text_features = outputs[0]
                else:
                    hidden = getattr(outputs, "last_hidden_state", None)
                    if hidden is None:
                        raise RuntimeError("Não foi possível extrair embeddings de texto do modelo.")
                    # pooling simples CLS se existir, senão média
                    if hidden.size(1) > 1:
                        text_features = hidden[:, 0]
                    else:
                        text_features = hidden.mean(dim=1)

            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        return text_features
    
    def select_caption(self, captions: List[str]) -> str:
        """Seleciona a legenda conforme a política configurada (maior ou menor)."""
        if not captions:
            raise ValueError("Lista de captions vazia.")
        if self.caption_selection == "longest":
            return max(captions, key=len)
        else:
            return min(captions, key=len)
    
    def create_retrieval_pairs(self, num_samples: int = 1000, num_negatives: int = 9) -> Tuple[List[Dict], List[Dict]]:
        """
        Cria pares para teste de retrieval
        
        Args:
            num_samples: Número de amostras para teste
            num_negatives: Número de exemplos negativos por amostra
            
        Returns:
            Tupla com (pares_texto_imagem, pares_imagem_texto)
        """
        print(f"Criando {num_samples} pares de teste com {num_negatives} negativos cada...")
        
        # Amostra aleatória do dataset
        indices = random.sample(range(len(self.train_data)), num_samples)
        
        text_to_image_pairs = []
        image_to_text_pairs = []
        
        for idx in tqdm(indices, desc="Criando pares"):
            sample = self.train_data[idx]
            image = sample['image']
            captions = sample[self.caption_field]
            
            # Escolhe a legenda conforme a política (maior/menor)
            query_caption = self.select_caption(captions)
            
            # Cria pares para texto->imagem
            # Positivo: imagem correta
            # Negativos: imagens aleatórias
            negative_indices = random.sample(
                [i for i in range(len(self.train_data)) if i != idx], 
                num_negatives
            )
            negative_images = [self.train_data[i]['image'] for i in negative_indices]
            
            text_to_image_pairs.append({
                'query_text': query_caption,
                'positive_image': image,
                'negative_images': negative_images,
                'correct_idx': 0  # A imagem correta sempre está na posição 0
            })
            
            # Cria pares para imagem->texto
            # Positivo: legenda correta
            # Negativos: legendas de outras imagens
            negative_captions = []
            for neg_idx in negative_indices:
                neg_captions = self.train_data[neg_idx][self.caption_field]
                negative_captions.append(self.select_caption(neg_captions))
            
            image_to_text_pairs.append({
                'query_image': image,
                'positive_text': query_caption,
                'negative_texts': negative_captions,
                'correct_idx': 0  # O texto correto sempre está na posição 0
            })
        
        return text_to_image_pairs, image_to_text_pairs
    
    def evaluate_text_to_image(self, pairs: List[Dict]) -> Dict[str, float]:
        """
        Avalia a capacidade de encontrar imagens dadas legendas
        
        Args:
            pairs: Lista de pares (query_text, positive_image, negative_images, correct_idx)
            
        Returns:
            Dicionário com métricas de avaliação
        """
        print("Avaliando retrieval texto->imagem...")
        
        correct_predictions = 0
        recall_at_1 = 0
        recall_at_3 = 0
        recall_at_5 = 0
        total_predictions = len(pairs)
        
        for pair in tqdm(pairs, desc="Testando texto->imagem"):
            # Prepara as imagens (positiva + negativas)
            all_images = [pair['positive_image']] + pair['negative_images']
            
            # Codifica texto e imagens
            text_features = self.encode_texts([pair['query_text']])
            image_features = self.encode_images(all_images)
            
            # Calcula similaridade
            similarities = torch.cosine_similarity(text_features, image_features, dim=1)
            
            # Encontra a imagem mais similar
            predicted_idx = similarities.argmax().item()
            
            # Verifica se acertou
            if predicted_idx == pair['correct_idx']:
                correct_predictions += 1
            
            # Calcula Recall@K
            candidate_count = similarities.shape[0]
            max_k = min(5, candidate_count)
            topk_indices = similarities.topk(k=max_k).indices.tolist()
            if pair['correct_idx'] in topk_indices[:1]:
                recall_at_1 += 1
            if pair['correct_idx'] in topk_indices[:3]:
                recall_at_3 += 1
            if pair['correct_idx'] in topk_indices[:5]:
                recall_at_5 += 1
        
        accuracy = correct_predictions / total_predictions
        return {
            'accuracy': accuracy,
            'correct_predictions': correct_predictions,
            'total_predictions': total_predictions,
            'recall@1': recall_at_1 / total_predictions,
            'recall@3': recall_at_3 / total_predictions,
            'recall@5': recall_at_5 / total_predictions
        }
    
    def evaluate_image_to_text(self, pairs: List[Dict]) -> Dict[str, float]:
        """
        Avalia a capacidade de encontrar legendas dadas imagens
        
        Args:
            pairs: Lista de pares (query_image, positive_text, negative_texts, correct_idx)
            
        Returns:
            Dicionário com métricas de avaliação
        """
        print("Avaliando retrieval imagem->texto...")
        
        correct_predictions = 0
        total_predictions = len(pairs)
        
        for pair in tqdm(pairs, desc="Testando imagem->texto"):
            # Prepara os textos (positivo + negativos)
            all_texts = [pair['positive_text']] + pair['negative_texts']
            
            # Codifica imagem e textos
            image_features = self.encode_images([pair['query_image']])
            text_features = self.encode_texts(all_texts)
            
            # Calcula similaridade
            similarities = torch.cosine_similarity(image_features, text_features, dim=1)
            
            # Encontra o texto mais similar
            predicted_idx = similarities.argmax().item()
            
            # Verifica se acertou
            if predicted_idx == pair['correct_idx']:
                correct_predictions += 1
        
        accuracy = correct_predictions / total_predictions
        return {
            'accuracy': accuracy,
            'correct_predictions': correct_predictions,
            'total_predictions': total_predictions
        }
    
    def run_benchmark(self, num_samples: int = 1000, num_negatives: int = 9, metrics: List[str] = None, text_to_image_pairs: Optional[List[Dict]] = None, image_to_text_pairs: Optional[List[Dict]] = None) -> Dict[str, Dict[str, float]]:
        """
        Executa o benchmark completo
        
        Args:
            num_samples: Número de amostras para teste
            num_negatives: Número de exemplos negativos por amostra
            metrics: Lista de métricas a calcular. Opções: ri2t, rt2i, r@1, r@3, r@5
            
        Returns:
            Dicionário com resultados do benchmark
        """
        all_metrics = ["ri2t", "rt2i", "r@1", "r@3", "r@5"]
        if metrics is None or len(metrics) == 0:
            metrics = all_metrics
        else:
            # validação leve
            invalid = [m for m in metrics if m not in all_metrics]
            if invalid:
                raise ValueError(f"Métricas inválidas: {invalid}. Válidas: {all_metrics}")
        compute_t2i = any(m in metrics for m in ["rt2i", "r@1", "r@3", "r@5"])
        compute_i2t = "ri2t" in metrics

        print(f"Executando benchmark com {num_samples} amostras e {num_negatives} negativos...")
        print(f"Modelo: {self.model_name}")
        print(f"Device: {self.device}")
        print(f"Seleção de caption: {self.caption_selection}")
        print(f"Dataset: {self.dataset_id} | Split: {self.dataset_split}")
        print(f"Métricas selecionadas: {metrics}")
        print(f"Campo de captions: {self.caption_field}")
        
        # Cria ou reutiliza pares de teste apenas se necessário
        if compute_t2i or compute_i2t:
            if text_to_image_pairs is None or image_to_text_pairs is None:
                text_to_image_pairs, image_to_text_pairs = self.create_retrieval_pairs(num_samples, num_negatives)
        else:
            text_to_image_pairs, image_to_text_pairs = ([], [])
        
        # Avalia texto->imagem
        text_to_image_results = None
        if compute_t2i:
            text_to_image_results = self.evaluate_text_to_image(text_to_image_pairs)
        
        # Avalia imagem->texto
        image_to_text_results = None
        if compute_i2t:
            image_to_text_results = self.evaluate_image_to_text(image_to_text_pairs)
        
        # Calcula média geral
        overall_accuracy = None
        if compute_t2i and compute_i2t:
            overall_accuracy = (text_to_image_results['accuracy'] + image_to_text_results['accuracy']) / 2
        
        results = {}
        if text_to_image_results is not None:
            # Filtra recalls conforme métricas selecionadas
            if "rt2i" not in metrics:
                # Se precisão de t2i não foi solicitada, mas recalls foram, mantemos recalls e removemos accuracy
                text_to_image_results = {k: v for k, v in text_to_image_results.items() if k.startswith('recall@')}
            else:
                # Se foi solicitada, podemos ainda remover recalls não escolhidos
                pass
            # Remover recalls não selecionados
            for rk in ["recall@1", "recall@3", "recall@5"]:
                if rk == "recall@1" and "r@1" not in metrics and rk in text_to_image_results:
                    del text_to_image_results[rk]
                if rk == "recall@3" and "r@3" not in metrics and rk in text_to_image_results:
                    del text_to_image_results[rk]
                if rk == "recall@5" and "r@5" not in metrics and rk in text_to_image_results:
                    del text_to_image_results[rk]
            results['text_to_image'] = text_to_image_results
        if image_to_text_results is not None:
            results['image_to_text'] = image_to_text_results
        if overall_accuracy is not None:
            results['overall_accuracy'] = overall_accuracy
        
        return results

def main():
    """Função principal para executar o benchmark"""
    parser = argparse.ArgumentParser(description="Benchmark de retrieval para modelos CLIP-like")
    parser.add_argument("--caption-selection", choices=["longest", "shortest"], default="longest", help="Política para escolher a legenda por imagem")
    parser.add_argument("--num-samples", type=int, default=1000, help="Número de amostras para teste")
    parser.add_argument("--num-negatives", type=int, default=9, help="Número de negativos por amostra")
    parser.add_argument("--dataset-id", type=str, default="VerboVision/Flickr30k-PT-Framed30k", help="ID do dataset no HuggingFace Hub")
    parser.add_argument("--dataset-split", type=str, default="test", help="Split do dataset a ser usado")
    parser.add_argument("--metrics", nargs='*', default=["ri2t", "rt2i", "r@1", "r@3", "r@5"], help="Métricas a calcular: ri2t rt2i r@1 r@3 r@5")
    parser.add_argument("--caption-field", type=str, default="captions", help="Nome do campo no dataset que contém as captions")
    args = parser.parse_args()
    
    # Configuração do benchmark
    NUM_SAMPLES = args.num_samples  # Número de amostras para teste
    NUM_NEGATIVES = args.num_negatives   # Número de exemplos negativos por amostra
    
    # Inicializa o benchmark
    benchmark = CLIPRetrievalBenchmark(caption_selection=args.caption_selection, dataset_id=args.dataset_id, dataset_split=args.dataset_split, caption_field=args.caption_field)
    
    # Executa o benchmark
    start_time = time.time()
    results = benchmark.run_benchmark(NUM_SAMPLES, NUM_NEGATIVES, metrics=args.metrics)
    end_time = time.time()
    
    # Exibe resultados
    print("\n" + "="*60)
    print("RESULTADOS DO BENCHMARK DE RETRIEVAL")
    print("="*60)
    print(f"Modelo: {benchmark.model_name}")
    print(f"Tempo total: {end_time - start_time:.2f} segundos")
    print(f"Amostras testadas: {NUM_SAMPLES}")
    print(f"Negativos por amostra: {NUM_NEGATIVES}")
    print()
    
    if 'text_to_image' in results:
        print("Texto -> Imagem:")
        if 'accuracy' in results['text_to_image']:
            print(f"  Acurácia: {results['text_to_image']['accuracy']:.4f} ({results['text_to_image'].get('correct_predictions', 0)}/{results['text_to_image'].get('total_predictions', 0)})")
        for rk in ['recall@1', 'recall@3', 'recall@5']:
            if rk in results['text_to_image']:
                print(f"  {rk}: {results['text_to_image'][rk]:.4f}")
    print()
    
    if 'image_to_text' in results:
        print("Imagem -> Texto:")
        print(f"  Acurácia: {results['image_to_text']['accuracy']:.4f} ({results['image_to_text']['correct_predictions']}/{results['image_to_text']['total_predictions']})")
        print()
    
    if 'overall_accuracy' in results and results['overall_accuracy'] is not None:
        print(f"Acurácia Geral: {results['overall_accuracy']:.4f}")
    print("="*60)
    
    return results

if __name__ == "__main__":
    # Define seed para reprodutibilidade
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Executa o benchmark
    results = main()
