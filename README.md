# Mineração de Argumentos e Modelagem de Tópicos sobre o Debate da Escala 6x1 em Português

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![NLP](https://img.shields.io/badge/PLN-Portugu%C3%AAs%20(PT--BR)-green)
![License](https://img.shields.io/badge/Licen%C3%A7a-MIT-lightgrey)

Repositório oficial do projeto prático da disciplina **Tópicos Especiais em Processamento de Linguagem Natural (PLN)** — Programa de Pós-Graduação em Ciência da Computação (PPGCC / UFPA).

Este projeto apresenta um pipeline completo e reproduzível para **extração de corpus inédito, modelagem de tópicos e busca semântica de argumentos** em comentários do YouTube em português brasileiro (PT-BR) acerca do debate público sobre o fim da jornada de trabalho **Escala 6x1**.

---

## Sumário
1. [Visão Geral da Solução](#visão-geral-da-solução)
2. [Organização do Repositório](#organização-do-repositório)
3. [Descrição dos Dados (Corpus Inédito)](#descrição-dos-dados-corpus-inédito)
4. [Dependências e Requisitos](#dependências-e-requisitos)
5. [Instruções de Instalação e Execução](#instruções-de-instalação-e-execução)
6. [Resumo dos Resultados Experimentais](#resumo-dos-resultados-experimentais)
7. [Declaração de Uso de Ferramentas de IA](#declaração-de-uso-de-ferramentas-de-ia)

---

## Visão Geral da Solução

A solução compara dois paradigmas distintos de modelagem de tópicos sobre textos curtos e informais de redes sociais:
1. **Abordagem Clássica (Baseline):** Vetorização lexical esparsa via **TF-IDF** (unigramas e bigramas) combinada com **Fatoração de Matrizes Não Negativas (NMF)** ($k = 5$).
2. **Abordagem Neural (Proposta):** Representação semântica densa de 384 dimensões via **Sentence-Transformers** (`paraphrase-multilingual-MiniLM-L12-v2`) combinada com **BERTopic** (UMAP + HDBSCAN + c-TF-IDF).
3. **Protótipo Interativo (Aplicação Web):** Interface desenvolvida com **Gradio** que permite classificar novos comentários nos eixos temáticos descobertos e realizar **busca semântica** (via similaridade de cosseno) pelos argumentos reais mais próximos no corpus.

> **Nota de Escopo:** Esta ferramenta realiza descoberta não supervisionada de eixos temáticos e recuperação semântica de argumentos reais. Ela não realiza classificação supervisionada de postura (*Stance Detection*) nem geração sintética de texto.

---

## Organização do Repositório

```text
├── notebook_pln_escala_6x1.ipynb   # Notebook completo (coleta, limpeza, modelos, métricas e Gradio)
├── data/
│   ├── corpus_nao_rotulado.csv     # Corpus limpo e anonimizado (1.460 comentários únicos)
│   └── corpus_com_topicos.csv      # Corpus final enriquecido com os tópicos atribuídos pelo BERTopic
├── figures/
│   ├── comparacao_metricas.png     # Gráfico comparativo (TD@10, Coerência Cv e Coesão Intra
