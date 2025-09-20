import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoProcessor, AutoModel
from PIL import Image
import random
from typing import List, Tuple, Dict
import time
from tqdm import tqdm

class CLIPRetrievalBenchmark:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        """
        Inicializa o benchmark de retrieval para modelos CLIP-like
        
        Args:
            model_name: Nome do modelo CLIP a ser usado
        """
        self.model_name = model_name
        # Carrega modelo e processor de forma genérica para suportar CLIP/SigLIP/M-CLIP/MetaCLIP
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch.bfloat16)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # Carrega o dataset
        print("Carregando dataset VerboVision/Flickr30k-PT-Framed30k...")
        self.dataset = load_dataset("VerboVision/Flickr30k-PT-Framed30k")
        self.train_data = self.dataset['test']
        print(f"Dataset carregado com {len(self.train_data)} exemplos")
        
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
            captions = sample['captions']
            
            # Escolhe uma legenda aleatória como query
            query_caption = random.choice(captions)
            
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
                neg_captions = self.train_data[neg_idx]['captions']
                negative_captions.append(random.choice(neg_captions))
            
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
        
        accuracy = correct_predictions / total_predictions
        return {
            'accuracy': accuracy,
            'correct_predictions': correct_predictions,
            'total_predictions': total_predictions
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
    
    def run_benchmark(self, num_samples: int = 1000, num_negatives: int = 9) -> Dict[str, Dict[str, float]]:
        """
        Executa o benchmark completo
        
        Args:
            num_samples: Número de amostras para teste
            num_negatives: Número de exemplos negativos por amostra
            
        Returns:
            Dicionário com resultados do benchmark
        """
        print(f"Executando benchmark com {num_samples} amostras e {num_negatives} negativos...")
        print(f"Modelo: {self.model_name}")
        print(f"Device: {self.device}")
        
        # Cria pares de teste
        text_to_image_pairs, image_to_text_pairs = self.create_retrieval_pairs(num_samples, num_negatives)
        
        # Avalia texto->imagem
        text_to_image_results = self.evaluate_text_to_image(text_to_image_pairs)
        
        # Avalia imagem->texto
        image_to_text_results = self.evaluate_image_to_text(image_to_text_pairs)
        
        # Calcula média geral
        overall_accuracy = (text_to_image_results['accuracy'] + image_to_text_results['accuracy']) / 2
        
        results = {
            'text_to_image': text_to_image_results,
            'image_to_text': image_to_text_results,
            'overall_accuracy': overall_accuracy
        }
        
        return results

def main():
    """Função principal para executar o benchmark"""
    # Configuração do benchmark
    NUM_SAMPLES = 1000  # Número de amostras para teste
    NUM_NEGATIVES = 9   # Número de exemplos negativos por amostra
    
    # Inicializa o benchmark
    benchmark = CLIPRetrievalBenchmark()
    
    # Executa o benchmark
    start_time = time.time()
    results = benchmark.run_benchmark(NUM_SAMPLES, NUM_NEGATIVES)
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
    
    print("Texto -> Imagem:")
    print(f"  Acurácia: {results['text_to_image']['accuracy']:.4f} ({results['text_to_image']['correct_predictions']}/{results['text_to_image']['total_predictions']})")
    print()
    
    print("Imagem -> Texto:")
    print(f"  Acurácia: {results['image_to_text']['accuracy']:.4f} ({results['image_to_text']['correct_predictions']}/{results['image_to_text']['total_predictions']})")
    print()
    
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
