import numpy as np
from PIL import Image
import networkx as nx
from collections import defaultdict
import os
from scipy.spatial import KDTree
import time
from sklearn.cluster import KMeans
import cv2

class GraphImageCompressor:
    """
    Compressore di immagini basato sulla teoria dei grafi (OTTIMIZZATO)
    Ogni pixel è un nodo, i pixel simili sono connessi da archi.
    """
    
    def __init__(self):
        self.graph = None
        self.communities = None
        self.palette = None
        
    def compress_with_graph(self, input_path, output_path, similarity_threshold=30, max_colors=1000):
        """
        Comprime un'immagine usando la teoria dei grafi (VELOCE)
        
        Args:
            input_path: file PNG input
            output_path: file PNG output
            similarity_threshold: soglia di similarità colore (0-255)
            max_colors: limite colori per velocizzare (usa sampling se supera)
        """
        print(f"🔄 Caricamento immagine: {input_path}")
        img = Image.open(input_path)
        
        # Converti in RGB
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        img_array = np.array(img)
        height, width, _ = img_array.shape
        
        print(f"   Dimensioni: {width}x{height} pixel")
        print(f"   Totale pixel: {width * height:,}")
        
        # FASE 1: Costruzione del grafo dei colori (OTTIMIZZATO)
        print("\n📊 FASE 1: Costruzione grafo dei colori (OTTIMIZZATO)")
        t_start = time.time()
        color_graph = self._build_color_graph_fast(img_array, similarity_threshold, max_colors)
        t_elapsed = time.time() - t_start
        print(f"   Nodi (colori): {color_graph.number_of_nodes()}")
        print(f"   Archi (similarità): {color_graph.number_of_edges()}")
        print(f"   ⚡ Tempo: {t_elapsed:.2f} secondi")
        
        # FASE 2: Rilevamento comunità (clustering dei colori)
        print("\n🔍 FASE 2: Rilevamento comunità (color clustering)")
        t_start = time.time()
        communities = self._detect_communities(color_graph)
        t_elapsed = time.time() - t_start
        print(f"   Comunità trovate: {len(communities)}")
        print(f"   ⚡ Tempo: {t_elapsed:.2f} secondi")
        
        # FASE 3: Riduzione della palette con grafo
        print("\n🎨 FASE 3: Riduzione palette basata su grafo")
        t_start = time.time()
        reduced_palette = self._reduce_palette_graph(communities, color_graph)
        t_elapsed = time.time() - t_start
        print(f"   Colori originali: {color_graph.number_of_nodes()}")
        print(f"   Colori ridotti: {len(set(reduced_palette.values()))}")
        print(f"   ⚡ Tempo: {t_elapsed:.2f} secondi")
        
        # FASE 4: Ricostruzione immagine
        print("\n🖼️ FASE 4: Ricostruzione immagine compressa")
        t_start = time.time()
        compressed_img = self._reconstruct_image(img_array, reduced_palette)
        t_elapsed = time.time() - t_start
        print(f"   ⚡ Tempo: {t_elapsed:.2f} secondi")
        
        # Salva immagine
        compressed_img.save(output_path, 'PNG', optimize=True, compress_level=9)
        
        # Statistiche
        original_size = os.path.getsize(input_path)
        compressed_size = os.path.getsize(output_path)
        ratio = (1 - compressed_size / original_size) * 100
        
        print(f"\n✅ Compressione completata!")
        print(f"   Dimensione originale: {original_size / 1024:.2f} KB")
        print(f"   Dimensione compressa: {compressed_size / 1024:.2f} KB")
        print(f"   Riduzione: {ratio:.2f}%")
        
        return compressed_img
    
    def _build_color_graph_fast(self, img_array, threshold, max_colors):
        """
        Costruisce grafo usando KD-Tree per ricerca veloce (O(n log n) invece di O(n²))
        """
        height, width, _ = img_array.shape
        
        # Estrai colori unici
        pixels = img_array.reshape(-1, 3)
        unique_colors, inverse, counts = np.unique(pixels, axis=0, return_inverse=True, return_counts=True)
        
        n_colors = len(unique_colors)
        print(f"   Colori unici trovati: {n_colors}")
        
        # Se troppi colori, usa sampling intelligente
        if n_colors > max_colors:
            print(f"   ⚠️ Troppi colori ({n_colors}), uso sampling a {max_colors}")
            # Sampling basato su frequenza (mantiene colori più comuni)
            indices = np.argsort(counts)[-max_colors:]
            unique_colors = unique_colors[indices]
            counts = counts[indices]
            n_colors = max_colors
        
        # Crea grafo
        G = nx.Graph()
        
        # Aggiungi nodi
        for i, (color, count) in enumerate(zip(unique_colors, counts)):
            G.add_node(i, 
                      color=tuple(color), 
                      frequency=int(count),
                      rgb=color)
        
        # KD-Tree per ricerca veloce dei vicini
        print("   Costruzione KD-Tree per ricerca veloce...")
        kdtree = KDTree(unique_colors)
        
        # Trova vicini entro threshold per ogni colore
        print(f"   Ricerca colori simili (threshold={threshold})...")
        edges_added = 0
        
        for i, color in enumerate(unique_colors):
            # Query: tutti i colori entro distanza threshold
            indices = kdtree.query_ball_point(color, threshold)
            
            for j in indices:
                if i < j:  # Evita duplicati
                    distance = np.linalg.norm(unique_colors[i] - unique_colors[j])
                    weight = 1.0 / (distance + 1)
                    G.add_edge(i, j, weight=weight, distance=distance)
                    edges_added += 1
            
            # Progress indicator
            if (i + 1) % 100 == 0:
                print(f"   Processati {i+1}/{n_colors} colori ({edges_added} archi)", end='\r')
        
        print(f"   ✓ Processati {n_colors}/{n_colors} colori ({edges_added} archi)        ")
        
        return G
    
    def _detect_communities(self, graph):
        """
        Rileva comunità nel grafo usando algoritmo veloce
        """
        if graph.number_of_nodes() == 0:
            return []
        
        # Usa algoritmo greedy modularity (veloce)
        communities = nx.community.greedy_modularity_communities(graph, weight='weight')
        
        return list(communities)
    
    def _reduce_palette_graph(self, communities, graph):
        """
        Riduce la palette scegliendo il colore rappresentativo per ogni comunità
        """
        reduced_palette = {}
        
        for comm_id, community in enumerate(communities):
            if len(community) == 0:
                continue
                
            # Crea sottografo della comunità
            subgraph = graph.subgraph(community)
            
            # Trova il nodo più centrale (rappresentativo)
            if len(community) == 1:
                representative = list(community)[0]
            else:
                # Usa centralità pesata per frequenza
                centrality = {}
                for node in community:
                    freq = graph.nodes[node]['frequency']
                    degree = subgraph.degree(node, weight='weight')
                    centrality[node] = freq * (degree + 1)
                
                representative = max(centrality, key=centrality.get)
            
            # Mappa tutti i colori della comunità al rappresentativo
            rep_color = graph.nodes[representative]['color']
            
            for node in community:
                original_color = graph.nodes[node]['color']
                reduced_palette[original_color] = rep_color
        
        return reduced_palette
    
    def _reconstruct_image(self, img_array, palette_map):
        """
        Ricostruisce l'immagine usando la palette ridotta (VELOCE)
        """
        height, width, _ = img_array.shape
        
        # Crea lookup table per conversione veloce
        result = img_array.copy()
        
        # Applica palette
        for y in range(height):
            for x in range(width):
                original_color = tuple(img_array[y, x])
                if original_color in palette_map:
                    result[y, x] = palette_map[original_color]
        
        return Image.fromarray(result.astype('uint8'))


class GraphSuperpixelCompressor:
    """
    Compressore avanzato che usa superpixel + grafo di adiacenza (OTTIMIZZATO)
    """
    
    def compress_superpixel_graph(self, input_path, output_path, n_segments=300):
        """
        Compressione basata su grafo di superpixel (VELOCE)
        """
        print(f"🔄 Caricamento immagine: {input_path}")
        img = Image.open(input_path)
        
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        img_array = np.array(img)
        height, width, _ = img_array.shape
        
        print(f"   Dimensioni: {width}x{height} pixel")
        
        # FASE 1: Segmentazione intelligente con SLIC
        print(f"\n📐 FASE 1: Segmentazione intelligente in ~{n_segments} regioni")
        t_start = time.time()
        segments = self._slic_segmentation(img_array, n_segments)
        actual_segments = len(np.unique(segments))
        t_elapsed = time.time() - t_start
        print(f"   Regioni create: {actual_segments}")
        print(f"   ⚡ Tempo: {t_elapsed:.2f} secondi")
        
        # FASE 2: Costruzione grafo di adiacenza
        print("\n🕸️ FASE 2: Grafo di adiacenza regioni")
        t_start = time.time()
        region_graph = self._build_region_graph_fast(img_array, segments)
        t_elapsed = time.time() - t_start
        print(f"   Nodi (regioni): {region_graph.number_of_nodes()}")
        print(f"   Archi (adiacenze): {region_graph.number_of_edges()}")
        print(f"   ⚡ Tempo: {t_elapsed:.2f} secondi")
        
        # FASE 3: Merge di regioni simili
        print("\n🔗 FASE 3: Merge regioni simili via grafo")
        t_start = time.time()
        merged_segments = self._merge_similar_regions(region_graph, segments, threshold=40)
        final_regions = len(np.unique(merged_segments))
        t_elapsed = time.time() - t_start
        print(f"   Regioni finali: {final_regions}")
        print(f"   Riduzione regioni: {(1 - final_regions/actual_segments)*100:.1f}%")
        print(f"   ⚡ Tempo: {t_elapsed:.2f} secondi")
        
        # FASE 4: Ricostruzione
        print("\n🖼️ FASE 4: Ricostruzione immagine")
        t_start = time.time()
        compressed_img = self._reconstruct_from_segments(img_array, merged_segments)
        t_elapsed = time.time() - t_start
        print(f"   ⚡ Tempo: {t_elapsed:.2f} secondi")
        
        # Salva
        compressed_img.save(output_path, 'PNG', optimize=True, compress_level=9)
        
        # Statistiche
        original_size = os.path.getsize(input_path)
        compressed_size = os.path.getsize(output_path)
        ratio = (1 - compressed_size / original_size) * 100
        
        print(f"\n✅ Compressione completata!")
        print(f"   Dimensione originale: {original_size / 1024:.2f} KB")
        print(f"   Dimensione compressa: {compressed_size / 1024:.2f} KB")
        print(f"   Riduzione: {ratio:.2f}%")
        
        return compressed_img
    
    def _slic_segmentation(self, img_array, n_segments):
        """Segmentazione SLIC che rispetta i contorni"""
        try:
            # Converti per OpenCV
            img_opencv = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
            
            # SLIC superpixels
            slic = cv2.ximgproc.createSuperpixelSLIC(img_opencv, algorithm=cv2.ximgproc.SLICO, region_size=20)
            slic.iterate(10)
            
            # Get labels
            labels = slic.getLabels()
            return labels
            
        except Exception as e:
            print(f"   ⚠️ SLIC fallito, uso metodo alternativo: {e}")
            return self._fallback_segmentation(img_array, n_segments)
    
    def _fallback_segmentation(self, img_array, n_segments):
        """Segmentazione di fallback basata su K-means"""
        height, width, _ = img_array.shape
        
        # Prepara dati per clustering
        pixels = img_array.reshape(-1, 3).astype(np.float32)
        
        # K-means clustering
        kmeans = KMeans(n_clusters=n_segments, random_state=42, n_init=3)
        labels = kmeans.fit_predict(pixels)
        
        return labels.reshape(height, width)
    
    def _build_region_graph_fast(self, img_array, segments):
        """Costruisce grafo di adiacenza velocemente"""
        G = nx.Graph()
        
        # Calcola colore medio per ogni regione (VETTORIZZATO)
        unique_regions = np.unique(segments)
        region_colors = {}
        region_sizes = {}
        
        for region_id in unique_regions:
            mask = segments == region_id
            region_colors[region_id] = img_array[mask].mean(axis=0)
            region_sizes[region_id] = np.sum(mask)
            G.add_node(region_id, 
                      color=region_colors[region_id],
                      size=region_sizes[region_id])
        
        # Trova adiacenze (OTTIMIZZATO)
        height, width = segments.shape
        adjacencies = set()
        
        # Usa differenze per trovare confini
        # Confini orizzontali
        diff_h = segments[:, 1:] != segments[:, :-1]
        y_h, x_h = np.where(diff_h)
        for y, x in zip(y_h, x_h):
            r1, r2 = segments[y, x], segments[y, x + 1]
            if r1 != r2:
                adjacencies.add((min(r1, r2), max(r1, r2)))
        
        # Confini verticali
        diff_v = segments[1:, :] != segments[:-1, :]
        y_v, x_v = np.where(diff_v)
        for y, x in zip(y_v, x_v):
            r1, r2 = segments[y, x], segments[y + 1, x]
            if r1 != r2:
                adjacencies.add((min(r1, r2), max(r1, r2)))
        
        # Aggiungi archi
        for r1, r2 in adjacencies:
            color_dist = np.linalg.norm(region_colors[r1] - region_colors[r2])
            similarity = 1.0 / (color_dist + 1)
            G.add_edge(r1, r2, weight=similarity, distance=color_dist)
        
        return G
    
    def _merge_similar_regions(self, graph, segments, threshold=30):
        """Merge regioni simili con Union-Find"""
        # Union-Find per merge efficiente
        parent = {node: node for node in graph.nodes()}
        
        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]
        
        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                # Unisci sempre il più piccolo al più grande
                size_x = graph.nodes[px].get('size', 1)
                size_y = graph.nodes[py].get('size', 1)
                if size_x < size_y:
                    parent[px] = py
                else:
                    parent[py] = px
        
        # Merge regioni con distanza < threshold
        for r1, r2, data in graph.edges(data=True):
            if data['distance'] < threshold:
                union(r1, r2)
        
        # Riassegna ID unici per le regioni unite
        unique_parents = {}
        new_id = 0
        for region_id in np.unique(segments):
            root = find(region_id)
            if root not in unique_parents:
                unique_parents[root] = new_id
                new_id += 1
        
        # Applica merge
        merged = np.zeros_like(segments)
        for region_id in np.unique(segments):
            mask = segments == region_id
            root = find(region_id)
            merged[mask] = unique_parents[root]
        
        return merged
    
    def _reconstruct_from_segments(self, img_array, segments):
        """Ricostruisce con broadcasting NumPy (VELOCE)"""
        result = np.zeros_like(img_array)
        
        for region_id in np.unique(segments):
            mask = segments == region_id
            if np.any(mask):
                mean_color = img_array[mask].mean(axis=0).astype('uint8')
                result[mask] = mean_color
        
        return Image.fromarray(result)


def main():
    print("=" * 60)
    print("  COMPRESSIONE PNG CON TEORIA DEI GRAFI (MIGLIORATO)")
    print("=" * 60 + "\n")
    
    input_file = "input.png"
    
    if not os.path.exists(input_file):
        print(f"❌ Errore: '{input_file}' non trovato.")
        print("Crea un file PNG chiamato 'input.png' nella stessa cartella.")
        return
    
    print("Scegli il metodo di compressione:")
    print("1. Grafo dei Colori (color similarity graph) - VELOCE")
    print("2. Grafo di Superpixel (region adjacency graph) - QUALITÀ SUPERIORE")
    print("3. Entrambi\n")
    
    choice = input("Scelta [2]: ").strip() or "2"
    
    total_start = time.time()
    
    if choice in ["1", "3"]:
        print("\n" + "=" * 60)
        print("METODO 1: GRAFO DEI COLORI (OTTIMIZZATO)")
        print("=" * 60)
        compressor1 = GraphImageCompressor()
        compressor1.compress_with_graph(
            input_file, 
            "output_color_graph.png",
            similarity_threshold=30,
            max_colors=800
        )
    
    if choice in ["2", "3"]:
        print("\n" + "=" * 60)
        print("METODO 2: GRAFO DI SUPERPIXEL (MIGLIORATO)")
        print("=" * 60)
        compressor2 = GraphSuperpixelCompressor()
        compressor2.compress_superpixel_graph(
            input_file,
            "output_superpixel_graph.png",
            n_segments=500  # Aumentato per migliore qualità
        )
    
    total_time = time.time() - total_start
    
    print("\n" + "=" * 60)
    print(f"🎉 Processo completato in {total_time:.2f} secondi!")
    print("=" * 60)


if __name__ == "__main__":
    main()