# 🏠 Quanto vale meu imóvel? — Árvore de Regressão

Site que estima o **preço de venda de um imóvel em Itabuna-BA** a partir de **área, quartos e bairro**, com uma **faixa de erro**. Por trás, roda uma **Árvore de Regressão** (scikit-learn).

Trabalho de Mineração de Dados — UNEX · Tema 4: Estimador de preço de imóvel.

**Site:** [mineracao-de-dados-arvore-de-regressao-gnlyngzsdw6xsgkm4hwyya.streamlit.app](https://mineracao-de-dados-arvore-de-regressao-gnlyngzsdw6xsgkm4hwyya.streamlit.app)

**Dupla:** Eveny Castro de Almeida e Thiago Sanches Hohlenwerger

---

## O que o site faz

| Aba | O usuário informa | O site responde |
|---|---|---|
| Estimar preço | Área (m²), quartos e bairro | Preço estimado, faixa provável, preço do m² e o caminho da árvore que levou ao valor |
| Vários imóveis (CSV) | Arquivo com `area_m2`, `quartos`, `bairro` | Tabela com preço e faixa de cada linha (linhas inválidas recebem o motivo do erro) |
| Como funciona | — | Técnica, dados (simulados), preparação, métricas, gráficos e limitações |

## Como rodar

```bash
pip install -r requirements.txt

python gerar_dados.py      # (opcional) recria dados/imoveis_itabuna.csv
python modelo.py           # (opcional) re-treina e salva modelo/modelo_arvore.joblib
streamlit run app.py       # abre o site em http://localhost:8501
```

O notebook `treino.ipynb` faz o mesmo treino passo a passo, com gráficos. Para abrir: `pip install notebook` e `jupyter notebook treino.ipynb`.

Python testado: **3.13** (precisa ser 3.12 ou mais novo).

## Estrutura

```
├── app.py                  # site (Streamlit)
├── modelo.py               # preparação, treino, faixa de erro e previsão (usado pelo notebook e pelo site)
├── treino.ipynb            # notebook de treino, passo a passo
├── gerar_dados.py          # script que gera o dataset simulado
├── dados/imoveis_itabuna.csv
├── modelo/modelo_arvore.joblib   # modelo treinado (o site só carrega, não treina a cada acesso)
├── .streamlit/config.toml  # tema do site: cores e fontes
└── requirements.txt
```

## Dados (simulados)

Os dados **não são reais**. Foram gerados por `gerar_dados.py` (semente 42, sempre o mesmo resultado), com **1.512 linhas**.

**Regras usadas:**

| Coluna | Como foi gerada |
|---|---|
| `bairro` | 10 bairros de Itabuna sorteados com pesos. Cada um tem um preço base do m² entre R$ 2.000 (Nova Itabuna) e R$ 5.200 (Jardim Vitória). Valores ilustrativos. |
| `quartos` | 1 a 5 (2 e 3 são os mais comuns) |
| `area_m2` | 18 + quartos × (20 a 32 m²) + ruído normal (desvio 8 m²). 10% são "casas grandes" (área × 1,3 a 1,8). Limitada entre 25 e 500 m². |
| `preco` | área × preço base do m² × fatores × ruído, arredondado para o milhar |

**Fatores do preço:**
- economia de escala: imóveis maiores pagam um pouco menos por m² → `(área / 80) ^ −0,12`;
- quartos: +4% por quarto acima de 2;
- alto padrão: área > 180 m² em bairro com m² ≥ R$ 4.500 → +12%;
- **ruído** multiplicativo lognormal de ~10% (imóveis iguais não custam exatamente igual).

**Imperfeições inseridas de propósito** (para a preparação ter o que tratar): ausentes em área (3%), quartos (2%), bairro (2%) e preço (1%); grafias diferentes de bairro (`centro`, `Goes Calmon`); área com um zero a mais ou igual a 0; 12 linhas duplicadas.

## Preparação dos dados (`modelo.limpar_dados` + pipeline)

1. Remove duplicadas (15).
2. Padroniza bairros: 17 grafias → 10 bairros.
3. Remove linhas sem preço (15).
4. Remove valores impossíveis: área fora de 20–600 m² ou quartos fora de 1–6 (7).
5. No pipeline: ausentes de área e quartos → **mediana** do treino; bairro ausente → **mais frequente**; bairro → **one-hot**.

Ficam 1.475 imóveis: **80% treino (1.180)** e **20% teste (295)**.

## Técnica e resultado

- `DecisionTreeRegressor` dentro de um `Pipeline` (preparo + árvore).
- Parâmetros escolhidos por `GridSearchCV` com validação cruzada de 5 partes, minimizando o MAE:
  `max_depth` ∈ {4, 6, 8, 10, 12} e `min_samples_leaf` ∈ {5, 10, 20, 40}.
  Escolhidos: **max_depth = 12, min_samples_leaf = 5**.
  `min_samples_leaf = 1` foi descartado: a folha com um único imóvel decora o ruído (+5 m² chegou a derrubar o preço em 78%).
- **Faixa de erro:** percentis 10 e 90 do erro relativo `(real − previsto) / previsto`, medidos por validação cruzada no treino → previsão −18% até +20%.

**Métricas no teste (295 imóveis que o modelo não viu):**

| Métrica | Valor |
|---|---|
| MAE (erro médio) | R$ 40.394 |
| MAPE (erro percentual médio) | 13,8% |
| R² | 0,82 |
| MAE chutando sempre a média (baseline) | R$ 130.310 |
| Faixa de erro cobriu | 82% dos imóveis |

A árvore erra 69% menos que o baseline.

## Como alterar parâmetros

- **Notebook:** na primeira célula de código, mude `PARAMETROS_FIXOS = {"max_depth": 4, "min_samples_leaf": 10}` (ou `TEST_SIZE`, `GRADE`) e rode tudo.
- **Terminal:** `python modelo.py --max-depth 4 --min-leaf 10` (sem argumentos, volta a usar o GridSearch).
- Depois, reinicie o site (`streamlit run app.py`). No Streamlit Cloud, faça commit do novo `modelo/modelo_arvore.joblib`.
- Limites aceitos nas entradas: `LIMITES` em `modelo.py`. Preços dos bairros: `BAIRROS` em `gerar_dados.py`.

## Deploy (Streamlit Community Cloud)

1. Suba este repositório para o GitHub (público).
2. Em [share.streamlit.io](https://share.streamlit.io): **Create app** → escolha o repositório, branch `main`, arquivo `app.py`.
3. Em **Advanced settings**, escolha **Python 3.13**.
4. **Deploy**. Se o `.joblib` não abrir por diferença de versão, o site re-treina sozinho ao iniciar (plano B em `app.py`).

## Limitações

- Dados simulados: servem para demonstrar a técnica, não para avaliar um imóvel de verdade.
- A árvore não extrapola: acima da maior área do treino (370 m²), o preço para de crescer. O site avisa.
- O preço muda em degraus (imóveis na mesma folha recebem o mesmo valor) e pode cair um pouco entre folhas vizinhas.
- Só considera área, quartos e bairro (sem vagas, conservação, tipo de imóvel etc.).
- Erro maior em imóveis caros: o RMSE (R$ 75.588) é bem maior que o MAE.
- A limpeza deixou passar um erro de digitação (54 m² registrado como 540 m²), porque ficou abaixo do limite de 600 m². Um filtro de área por quarto pegaria esse caso.

## Uso de IA

- **Ferramenta:** Claude (Anthropic).
- **Para quê:** gerar a primeira versão do script de simulação, do `modelo.py`, do notebook, do site e da interface, deste README, do relatório e dos slides da apresentação.
- **O que a dupla fez com o que a IA gerou:**
  - **Eveny Castro de Almeida:** revisou as regras do script de simulação e a preparação dos dados, rodou o notebook de treino, conferiu as métricas e a faixa de erro e revisou o relatório.
  - **Thiago Sanches Hohlenwerger:** revisou e testou o site (formulário, validação das entradas, upload de CSV e avisos), publicou no Streamlit Community Cloud, organizou o repositório no GitHub e ajustou a interface e este README.
  - **Os dois:** estudaram o código para explicar as escolhas e testaram as alterações ao vivo, como mudar `max_depth` e `min_samples_leaf` e re-treinar o modelo.

Nenhuma senha, chave ou dado pessoal está no repositório.

## Dupla

| Integrante | Tarefas |
|---|---|
| Eveny Castro de Almeida | Dados simulados e suas regras (`gerar_dados.py`); preparação dos dados (limpeza, valores ausentes, one-hot); treino e avaliação no notebook (GridSearch, métricas, faixa de erro); relatório e análise das limitações |
| Thiago Sanches Hohlenwerger | Site em Streamlit (`app.py`): formulário, validação das entradas, upload de CSV e interface; repositório no GitHub e publicação no Streamlit Community Cloud; README; testes do site e demonstração ao vivo |

Em conjunto: revisão do código, conferência dos resultados e ensaio da apresentação.
