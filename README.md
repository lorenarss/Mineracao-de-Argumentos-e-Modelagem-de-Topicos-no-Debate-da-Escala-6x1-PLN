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
│   ├── comparacao_metricas.png     # Gráfico comparativo (TD@10, Coerência Cv e Coesão Intra-Tópico)
│   ├── distribuicao_topicos.png    # Distribuição volumétrica dos comentários por eixo temático
│   └── grafico_topicos_6x1.html    # Visualização interativa c-TF-IDF gerada pelo BERTopic
├── requirements.txt                # Lista fixada de dependências Python
└── README.md                       # Documentação técnica e guia de reprodutibilidade
```

---

## Descrição dos Dados (Corpus Inédito)

Os dados foram coletados de um vídeo público de alta repercussão no **YouTube Shorts** (`ID: pzGVzHRtV78`, referente ao debate sobre a proposta de fim da escala 6x1), utilizando ordenação por **Popularidade** (`SORT_BY_POPULAR`).

### Pipeline de Limpeza e Ética (LGPD)
* **Coleta inicial:** 1.800 comentários brutos extraídos sem uso de chaves privadas.
* **Anonimização:** Todas as menções diretas a usuários (`@usuario`) foram substituídas pelo token genérico `@USER` via expressões regulares.
* **Filtragem:** Remoção de links externos (`http://`, `www.`), duplicatas exatas e textos com menos de 15 caracteres.
* **Volume final:** **1.460 comentários únicos** em português brasileiro.

### Dicionário de Variáveis (`corpus_com_topicos.csv`)

| Coluna | Tipo | Descrição |
| :--- | :--- | :--- |
| `comment_id` | `string` | Identificador sequencial anonimizado do comentário (`c_0000` a `c_1799`). |
| `texto_original` | `string` | Texto bruto extraído antes da limpeza (sem identificadores de autor). |
| `texto_limpo` | `string` | Texto normalizado, sem URLs e com menções substituídas por `@USER`. |
| `likes` | `int` | Número de curtidas recebidas pelo comentário no momento da coleta. |
| `tempo` | `string` | Marcação temporal relativa fornecida pela plataforma. |
| `eh_resposta` | `bool` | Indica se o registro é uma resposta a outro comentário (`True`/`False`). |
| `topico_bertopic` | `int` | ID do tópico atribuído pelo BERTopic (`0` a `4` para temas principais; `-1` para ruído/dispersão). |

---

## Dependências e Requisitos

* **Ambiente recomendado:** Google Colab (Python 3.10+) ou ambiente local Linux/Windows com mínimo de 4 GB de RAM (GPU T4 opcional para acelerar a inferência dos *embeddings*).
* **Principais bibliotecas (`requirements.txt`):**

```text
youtube-comment-downloader>=0.1.76
pandas>=2.2.0
numpy>=1.26.0
scikit-learn>=1.5.0
gensim>=4.3.2
sentence-transformers>=3.0.0
bertopic>=0.16.0
torch>=2.2.0
matplotlib>=3.8.0
gradio>=4.44.0
```

---

## Instruções de Instalação e Execução

### Opção 1: Execução Direta no Google Colab (Recomendado)
1. Abra o arquivo `notebook_pln_escala_6x1.ipynb` no **Google Colab**.
2. *(Opcional)* Ative a aceleração por hardware em **Ambiente de execução > Alterar o tipo de ambiente de execução > GPU T4**.
3. Execute as células sequencialmente (**Ambiente de execução > Executar tudo**):
   * **Seção 1:** Instala todas as dependências necessárias.
   * **Seção 2:** Executa a coleta, limpeza e anonimização do corpus (ou utiliza diretamente `data/corpus_nao_rotulado.csv` para reprodutibilidade exata da amostra avaliada).
   * **Seção 3:** Ajusta e compara os modelos **TF-IDF + NMF** e **BERTopic**.
   * **Seções 4 e 5:** Calcula as métricas quantitativas ($TD@10$, $C_v$, Coesão Intra-Tópico) e exporta os gráficos em 300 DPI.
   * **Seção 6:** Inicializa a aplicação web interativa em **Gradio** (gera uma URL pública temporária `*.gradio.live`).

### Opção 2: Execução Local via Terminal
```bash
# 1. Clone o repositório
git clone https://github.com/lorenarss/pln-escala-6x1.git
cd pln-escala-6x1

# 2. Crie e ative um ambiente virtual
python -m venv venv
source venv/bin/activate  # No Windows: venv\Scripts\activate

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Inicie o Jupyter Notebook
jupyter notebook notebook_pln_escala_6x1.ipynb
```

> **Nota sobre Reprodutibilidade:** As etapas de amostragem, redução de dimensionalidade (UMAP) e fatoração matricial (NMF) utilizam `random_state=42`. O arquivo `data/corpus_nao_rotulado.csv` encontra-se versionado neste repositório para garantir que qualquer execução reproduza exatamente os mesmos 1.460 comentários analisados no relatório técnico, independentemente de alterações futuras nos comentários do YouTube.

---

## Resumo dos Resultados Experimentais

| Métrica Avaliativa | TF-IDF + NMF (Baseline) | BERTopic + MiniLM (Proposto) |
| :--- | :---: | :---: |
| **Número de Tópicos Principais ($K$)** | 5 | 5 (+1 cluster de ruído) |
| **Diversidade de Tópicos ($TD@10$)** $\uparrow$ | **0,9600** | 0,9000 |
| **Coerência Semântica ($C_v$)** $\uparrow$ | **0,5378** | 0,4134 |
| **Coesão Semântica Intra-Tópico (Cosseno)** $\uparrow$ | 0,2957 | **0,4107** (+38,9%) |
| **Taxa de Cobertura Temática** | 100,0% | 79,6% (1.162 docs) |
| **Isolamento de Ruído (`Tópico -1`)** | 0,0% | **20,4%** (298 docs) |

---

## Declaração de Uso de Ferramentas de IA

Em conformidade com as normas da disciplina, declara-se que a ferramenta **Gemini** foi utilizada como assistente de apoio à escrita de código Python, estruturação de métricas avaliativas e formatação documental (LaTeX/Markdown). Toda a execução experimental, validação dos dados, curadoria das métricas e revisão final foram conduzidas integralmente pela autora.
