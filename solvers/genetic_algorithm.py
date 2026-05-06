"""
Centro Universitário FEI - Departamento de Engenharia Elétrica
Disciplina: PEL 202 - Introdução a Inteligência Artificial
Projeto: Resolução do TSP via Algoritmo Genético
Professor: Rafael Gomes Alves
Aluno(a): Rodrigo Moreira Doraciotto
Data: 2026
Descrição: Implementação de lógica de otimização para o Caixeiro Viajante.
"""

from core.base_solver import TSPSolver
import numpy as np
from typing import List, Tuple
import random

class GeneticAlgorithm(TSPSolver):
    def __init__(self, cities: np.ndarray, params: dict):
        """Inicializa o solver com os parâmetros do Algoritmo Genético.
        Args:
            - cities (np.ndarray): Matriz de coordenadas das cidades.
            - params (dict): Dicionário de parâmetros do algoritmo (ex: pop_size, mutation_rate).
        Returns:
            - None
        """
        super().__init__(cities, params)
        self.pop_size = params.get("pop_size", 100)
        self.mutation_rate = params.get("mutation_rate", 0.01)
        self.population = self._init_population()
        
    def _init_population(self) -> List[List[int]]:
        """Gera uma população inicial aleatória.
        A população é composta por indivíduos, onde cada indivíduo é uma permutação das cidades representando um caminho.
        Exemplo: Se temos 5 cidades, um indivíduo pode ser [0, 2, 4, 1, 3], indicando a ordem de visitação das cidades.
        Args:
            - None
        Returns: 
            - List[List[int]]: Lista de indivíduos (caminhos) na população.
        """
        pop = []
        for _ in range(self.pop_size): 
            individual = list(range(self.num_cities)) #
            np.random.shuffle(individual) 
            pop.append(individual)
        return pop 

    def evolve(self) -> None:
        """
        Executa uma geração do Algoritmo Genético.
        Args:
            - None
        Returns:
            - None
        """        
        fitness_scores = []
        
        for individual in self.population:
            dist = self.calculate_total_distance(individual)
            fitness = 1 / dist
            
            fitness_scores.append(fitness)
            
            if dist < self.best_distance:
                self.best_distance = dist
                self.best_path = individual.copy()
        
        # Elitismo
        new_population = []

        best_gen_idx = np.argmax(fitness_scores)
        best_gen = self.population[best_gen_idx]
        new_population.append(best_gen.copy())
            
        while len(new_population) < len(self.population):
            parent1 = self._tournament(fitness_scores)
            parent2 = self._tournament(fitness_scores)
            
            child = self._crossover(parent1, parent2)
            child = self._mutate(child)
            
            new_population.append(child)
        
        self.population = new_population
        
        self.history.append(self.best_distance)

    def _crossover(self, parent1: List[int], parent2: List[int]) -> List[int]:
        """
        Realiza o cruzamento entre dois pais para gerar um filho.
        Utilize operadores adequados para o TSP.
        Args:
            - parent1 (List[int]): Primeiro pai.
            - parent2 (List[int]): Segundo pai.
        Returns:
            - List[int]: Filho gerado.
        """
        size = len(parent1)
    
        start = random.randint(0, size - 1)
        end = random.randint(start, size)
        
        child = [-1] * size
        
        for i in range(start, end):
            child[i] = parent1[i]
        
        current_index = end % size
        
        for city in parent2:
            if city not in child:
                child[current_index] = city
                current_index = (current_index + 1) % size
        
        return child


    def _mutate(self, individual: List[int]) -> List[int]:
        """
        Aplica mutação em um indivíduo
        Args:
            - individual (List[int]): Indivíduo a ser mutado.
        Returns:
            - List[int]: Indivíduo mutado.
        """
        size = len(individual)
    
        if random.random() < self.mutation_rate:
            i, j = random.sample(range(size), 2)
            individual[i], individual[j] = individual[j], individual[i]        
        
        return individual

    def _tournament(self, fitness_scores: List[float]) -> List[int]:
        size = max(2, len(self.population) // 10)
        indices = random.sample(range(len(self.population)), size)
        best = max(indices, key=lambda i: fitness_scores[i])
        return self.population[best]
