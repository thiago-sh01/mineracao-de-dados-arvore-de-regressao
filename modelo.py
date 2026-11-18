"""
Núcleo do projeto: preparação dos dados, treino da Árvore de Regressão,
faixa de erro e previsão.

O mesmo código é usado pelo notebook (treino.ipynb) e pelo site (app.py),
assim o que foi treinado é exatamente o que o site usa.

Re-treinar pelo terminal:
    python modelo.py                              # busca os melhores parâmetros (GridSearch)
    python modelo.py --max-depth 4 --min-leaf 10  # parâmetros fixos (ex.: mudança ao vivo)
"""

import argparse
import io
import unicodedata
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

# ---------------------------------------------------------------------------
# Configurações
# ---------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent
CAMINHO_DADOS = RAIZ / "dados" / "imoveis_itabuna.csv"
CAMINHO_MODELO = RAIZ / "modelo" / "modelo_arvore.joblib"

NUMERICAS = ["area_m2", "quartos"]
CATEGORICAS = ["bairro"]
FEATURES = NUMERICAS + CATEGORICAS
ALVO = "preco"

# Valores aceitos. Fora disso é erro de digitação ou imóvel fora do escopo do site.
LIMITES = {"area_m2": (20, 600), "quartos": (1, 6)}

TEST_SIZE = 0.2          # 20% dos dados ficam separados para o teste final
RANDOM_STATE = 42        # semente: garante que o resultado se repete
COBERTURA_FAIXA = 0.80   # a faixa de erro deve conter o preço real em ~80% dos casos
N_FOLDS = 5              # validação cruzada com 5 partes

# Combinações testadas na busca de parâmetros.
# - min_samples_leaf começa em 5: folha com 1 imóvel "decora" o ruído e gera saltos
#   absurdos de preço (testamos: com 1, +5 m² chegou a derrubar o preço em 78%).
# - max_depth vai até 12 para a árvore continuar interpretável.
GRADE_PADRAO = {
    "arvore__max_depth": [4, 6, 8, 10, 12],
    "arvore__min_samples_leaf": [5, 10, 20, 40],
}


# ---------------------------------------------------------------------------
# 1. Dados e preparação
# ---------------------------------------------------------------------------
def carregar_dados(caminho=CAMINHO_DADOS):
    return pd.read_csv(caminho)


def normalizar_texto(valor):
    """'  Góes CALMON ' -> 'goes calmon' (sem acento, minúsculo, sem espaços extras)."""
    if not isinstance(valor, str):
        return None
    sem_acento = unicodedata.normalize("NFKD", valor).encode("ascii", "ignore").decode()
    return " ".join(sem_acento.lower().split()) or None


def limpar_dados(df):
    """
    Limpa o dataset bruto e devolve (df_limpo, relatorio).

    Passos:
      1. Remove linhas duplicadas.
      2. Padroniza o nome dos bairros ('centro', ' CENTRO ' -> 'Centro').
      3. Remove linhas sem preço (não servem para treinar).
      4. Remove valores impossíveis (área ou quartos fora dos LIMITES).
    Valores AUSENTES de área, quartos e bairro NÃO são removidos aqui:
    eles são preenchidos dentro do pipeline (SimpleImputer), passo 'preparo'.
    """
    relatorio = {"linhas_iniciais": len(df)}
    df = df.copy()

    # 1. Duplicadas
    n = len(df)
    df = df.drop_duplicates()
    relatorio["duplicadas_removidas"] = n - len(df)

    # 2. Bairros: cada grafia vira a forma mais comum do mesmo nome
    chave = df["bairro"].map(normalizar_texto)
    grafias_antes = df["bairro"].nunique()
    grafia_oficial = (
        pd.DataFrame({"chave": chave, "bairro": df["bairro"].astype(object)})
        .dropna()
        .assign(bairro=lambda d: d["bairro"].str.strip())
        .groupby("chave")["bairro"]
        .agg(lambda s: s.mode().iloc[0])
    )
    df["bairro"] = chave.map(grafia_oficial).astype(object)
    relatorio["bairros_padronizados"] = f"{grafias_antes} grafias → {df['bairro'].nunique()} bairros"

    # 3. Sem preço
    n = len(df)
    df = df.dropna(subset=[ALVO])
    relatorio["sem_preco_removidas"] = n - len(df)

    # 4. Valores impossíveis (ausentes passam: o pipeline preenche)
    fora = pd.Series(False, index=df.index)
    for coluna, (minimo, maximo) in LIMITES.items():
        fora |= df[coluna].notna() & ~df[coluna].between(minimo, maximo)
    relatorio["valores_impossiveis_removidos"] = int(fora.sum())
    df = df[~fora]

    relatorio["ausentes_preenchidos_no_pipeline"] = {
        coluna: int(qtd) for coluna, qtd in df[FEATURES].isna().sum().items()
    }
    relatorio["linhas_finais"] = len(df)
    return df.reset_index(drop=True), relatorio


def dividir(df, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Separa treino e teste. O teste só é usado no final, para medir o erro."""
    return train_test_split(df[FEATURES], df[ALVO], test_size=test_size, random_state=random_state)


# ---------------------------------------------------------------------------
# 2. Modelo
# ---------------------------------------------------------------------------
def construir_pipeline(max_depth=None, min_samples_leaf=1, random_state=RANDOM_STATE):
    """
    Pipeline = preparo + árvore.
      - área e quartos ausentes -> mediana do treino
      - bairro ausente -> bairro mais frequente do treino
      - bairro (texto) -> one-hot (uma coluna 0/1 por bairro)
      - DecisionTreeRegressor
    """
    preparo = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), NUMERICAS),
            (
                "cat",
                Pipeline(
                    [
                        ("imputar", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAS,
            ),
        ],
        verbose_feature_names_out=False,
    )
    arvore = DecisionTreeRegressor(
        max_depth=max_depth,            # profundidade máxima (quantas perguntas seguidas)
        min_samples_leaf=min_samples_leaf,  # mínimo de imóveis em cada folha
        random_state=random_state,
    )
    return Pipeline([("preparo", preparo), ("arvore", arvore)])


def _folds(random_state=RANDOM_STATE):
    return KFold(n_splits=N_FOLDS, shuffle=True, random_state=random_state)


def buscar_hiperparametros(X_treino, y_treino, grade=None, random_state=RANDOM_STATE):
    """Testa todas as combinações da grade com validação cruzada (5 partes) e escolhe o menor MAE."""
    busca = GridSearchCV(
        construir_pipeline(random_state=random_state),
        grade or GRADE_PADRAO,
        scoring="neg_mean_absolute_error",
        cv=_folds(random_state),
        return_train_score=True,
    )
    busca.fit(X_treino, y_treino)
    return busca


def parametros_da_busca(busca):
    """{'arvore__max_depth': 6, ...} -> {'max_depth': 6, ...}"""
    return {chave.replace("arvore__", ""): valor for chave, valor in busca.best_params_.items()}


def calibrar_faixa(pipeline, X_treino, y_treino, cobertura=COBERTURA_FAIXA, random_state=RANDOM_STATE):
    """
    Calcula a faixa de erro RELATIVA usando previsões 'fora da amostra' (validação cruzada) no treino.

    erro_relativo = (real - previsto) / previsto
    Pegamos os percentis 10 e 90 desse erro (para cobertura de 80%).
    Ex.: (-0,15; +0,16) => faixa = previsão x 0,85 até previsão x 1,16.
    """
    previsto = cross_val_predict(clone(pipeline), X_treino, y_treino, cv=_folds(random_state))
    erro_relativo = (np.asarray(y_treino) - previsto) / previsto
    alfa = (1 - cobertura) / 2
    return float(np.quantile(erro_relativo, alfa)), float(np.quantile(erro_relativo, 1 - alfa))


def avaliar(pipeline, X_treino, y_treino, X_teste, y_teste, faixa):
    """Métricas no conjunto de TESTE (dados que o modelo nunca viu)."""
    previsto = pipeline.predict(X_teste)
    baseline = np.full(len(y_teste), float(np.mean(y_treino)))  # "chutar a média" sempre
    minimo, maximo = previsto * (1 + faixa[0]), previsto * (1 + faixa[1])
    metricas = {
        "mae": float(mean_absolute_error(y_teste, previsto)),
        "rmse": float(np.sqrt(mean_squared_error(y_teste, previsto))),
        "r2": float(r2_score(y_teste, previsto)),
        "mape": float(mean_absolute_percentage_error(y_teste, previsto)),
        "mae_treino": float(mean_absolute_error(y_treino, pipeline.predict(X_treino))),
        "mae_baseline": float(mean_absolute_error(y_teste, baseline)),
        "cobertura_faixa_teste": float(np.mean((y_teste >= minimo) & (y_teste <= maximo))),
    }
    return metricas, previsto


def importancias(pipeline):
    """Importância de cada variável. As colunas one-hot de bairro são somadas em 'bairro'."""
    nomes = pipeline.named_steps["preparo"].get_feature_names_out()
    valores = pipeline.named_steps["arvore"].feature_importances_
    total = {}
    for nome, valor in zip(nomes, valores):
        chave = "bairro" if nome.startswith("bairro_") else nome
        total[chave] = total.get(chave, 0.0) + float(valor)
    return dict(sorted(total.items(), key=lambda kv: -kv[1]))


# ---------------------------------------------------------------------------
# 3. Salvar / carregar
# ---------------------------------------------------------------------------
def montar_pacote(pipeline, df_limpo, relatorio, X_treino, X_teste, y_teste, previsto_teste,
                  metricas, faixa, parametros):
    """Tudo o que o site precisa, em um único arquivo .joblib (sem treinar a cada acesso)."""
    return {
        "pipeline": pipeline,
        "parametros": parametros,
        "metricas": metricas,
        "faixa_relativa": faixa,
        "cobertura": COBERTURA_FAIXA,
        "bairros": sorted(df_limpo["bairro"].dropna().unique().tolist()),
        "faixa_treino": {
            col: (float(X_treino[col].min()), float(X_treino[col].max())) for col in NUMERICAS
        },
        "importancias": importancias(pipeline),
        "teste_real": [float(v) for v in y_teste],
        "teste_previsto": [float(v) for v in previsto_teste],
        "relatorio_limpeza": relatorio,
        "n_linhas": len(df_limpo),
        "n_treino": len(X_treino),
        "n_teste": len(X_teste),
        "versao_sklearn": sklearn.__version__,
        "treinado_em": datetime.now().isoformat(timespec="minutes"),
    }


def salvar_pacote(pacote, caminho=CAMINHO_MODELO):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pacote, caminho)
    return caminho


def carregar_pacote(caminho=CAMINHO_MODELO):
    return joblib.load(caminho)


def treinar_completo(parametros=None, caminho_dados=CAMINHO_DADOS, test_size=TEST_SIZE,
                     random_state=RANDOM_STATE):
    """Executa o fluxo inteiro: dados -> limpeza -> divisão -> (busca) -> treino -> faixa -> avaliação."""
    df_limpo, relatorio = limpar_dados(carregar_dados(caminho_dados))
    X_treino, X_teste, y_treino, y_teste = dividir(df_limpo, test_size, random_state)

    if parametros is None:
        parametros = parametros_da_busca(buscar_hiperparametros(X_treino, y_treino, random_state=random_state))

    pipeline = construir_pipeline(**parametros, random_state=random_state).fit(X_treino, y_treino)
    faixa = calibrar_faixa(pipeline, X_treino, y_treino, random_state=random_state)
    metricas, previsto = avaliar(pipeline, X_treino, y_treino, X_teste, y_teste, faixa)
    return montar_pacote(pipeline, df_limpo, relatorio, X_treino, X_teste, y_teste, previsto,
                         metricas, faixa, parametros)


# ---------------------------------------------------------------------------
# 4. Validação de entrada e previsão (usado pelo site)
# ---------------------------------------------------------------------------
def _para_numero(valor):
    """Converte '85', '85.5' ou '85,5' em número. Devolve None se não for um número válido."""
    if valor is None or isinstance(valor, bool):
        return None
    if isinstance(valor, str):
        valor = valor.strip().replace(",", ".")
        if not valor:
            return None
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return None
    return numero if np.isfinite(numero) else None


def padronizar_bairro(valor, bairros_validos):
    """Acha o bairro na lista oficial ignorando acento, maiúsculas e espaços. None se não existir."""
    chave = normalizar_texto(valor)
    for bairro in bairros_validos:
        if normalizar_texto(bairro) == chave:
            return bairro
    return None


def validar_imovel(area, quartos, bairro, bairros_validos):
    """Confere uma entrada. Devolve (imovel, erros). Se houver erro, imovel = None."""
    erros = []

    def vazio(valor):
        return valor is None or (isinstance(valor, float) and np.isnan(valor)) or str(valor).strip() == ""

    area_num = _para_numero(area)
    a_min, a_max = LIMITES["area_m2"]
    if vazio(area):
        erros.append("informe a área")
    elif area_num is None:
        erros.append("a área precisa ser um número")
    elif not a_min <= area_num <= a_max:
        erros.append(f"a área deve estar entre {a_min} e {a_max} m²")

    quartos_num = _para_numero(quartos)
    q_min, q_max = LIMITES["quartos"]
    if vazio(quartos):
        erros.append("informe os quartos")
    elif quartos_num is None:
        erros.append("quartos precisa ser um número")
    elif quartos_num != int(quartos_num):
        erros.append("quartos precisa ser um número inteiro")
    elif not q_min <= quartos_num <= q_max:
        erros.append(f"quartos deve estar entre {q_min} e {q_max}")

    bairro_ok = padronizar_bairro(bairro, bairros_validos)
    if bairro_ok is None:
        erros.append("informe o bairro" if not normalizar_texto(bairro) else f"bairro '{bairro}' não está na base")

    if erros:
        return None, erros
    return {"area_m2": area_num, "quartos": int(quartos_num), "bairro": bairro_ok}, []


def prever_lote(pacote, imoveis):
    """Recebe um DataFrame com area_m2, quartos e bairro (já validados). Devolve preço e faixa."""
    X = pd.DataFrame(imoveis, columns=FEATURES)
    preco = pacote["pipeline"].predict(X)
    baixo, alto = pacote["faixa_relativa"]
    return pd.DataFrame(
        {"preco_estimado": preco, "faixa_min": preco * (1 + baixo), "faixa_max": preco * (1 + alto)},
        index=X.index,
    )


def ler_csv(conteudo):
    """Lê um CSV enviado pelo usuário (bytes). Aceita ',' ou ';' e acentos em UTF-8 ou Latin-1."""
    try:
        texto = conteudo.decode("utf-8-sig")
    except UnicodeDecodeError:
        texto = conteudo.decode("latin-1")
    # dtype=str: tudo chega como texto e a validação converte ("85,5" também vale)
    return pd.read_csv(io.StringIO(texto), sep=None, engine="python", dtype=str)


def estimar_tabela(pacote, df, max_linhas=1000):
    """
    Estima vários imóveis de uma vez (upload de CSV).
    Aceita variações no nome das colunas ('Área (m²)', 'AREA', 'Quartos'...).
    Linhas inválidas não quebram o processo: recebem a descrição do erro na coluna 'status'.
    """
    mapa = {}
    for coluna in df.columns:
        chave = normalizar_texto(str(coluna)) or ""
        for prefixo, destino in (("area", "area_m2"), ("quarto", "quartos"), ("bairro", "bairro")):
            if chave.startswith(prefixo):
                mapa[coluna] = destino
    df = df.rename(columns=mapa)

    if df.columns.duplicated().any():
        raise ValueError("há colunas repetidas (ex.: duas colunas de área)")
    faltando = [c for c in FEATURES if c not in df.columns]
    if faltando:
        raise ValueError(f"faltam as colunas: {', '.join(faltando)}")
    if df.empty:
        raise ValueError("o arquivo não tem linhas")
    if len(df) > max_linhas:
        raise ValueError(f"o arquivo tem {len(df)} linhas; o limite é {max_linhas}")

    df = df[FEATURES].reset_index(drop=True)
    validos, status = {}, {}
    for i, linha in df.iterrows():
        imovel, erros = validar_imovel(linha["area_m2"], linha["quartos"], linha["bairro"], pacote["bairros"])
        if erros:
            status[i] = "erro: " + "; ".join(erros)
        else:
            validos[i] = imovel

    saida = df.copy()
    for coluna in ("preco_estimado", "faixa_min", "faixa_max"):
        saida[coluna] = np.nan
    if validos:
        previsoes = prever_lote(pacote, pd.DataFrame.from_dict(validos, orient="index"))
        saida.loc[previsoes.index, previsoes.columns] = previsoes
    saida["status"] = [status.get(i, "ok") for i in saida.index]
    return saida


def prever(pacote, imovel):
    """Previsão de um imóvel, com a faixa e o caminho percorrido na árvore."""
    X = pd.DataFrame([imovel], columns=FEATURES)
    resultado = prever_lote(pacote, X).iloc[0].to_dict()

    pipeline = pacote["pipeline"]
    X_transformado = pipeline.named_steps["preparo"].transform(X)
    arvore = pipeline.named_steps["arvore"]
    folha = int(arvore.apply(X_transformado)[0])
    resultado["imoveis_na_folha"] = int(arvore.tree_.n_node_samples[folha])
    resultado["caminho"] = explicar_caminho(pipeline, X_transformado)
    resultado["resumo"] = resumir_caminho(pipeline, X_transformado)
    return resultado


def _num_br(valor):
    texto = f"{valor:.1f}".replace(".", ",")
    return texto[:-2] if texto.endswith(",0") else texto


def explicar_caminho(pipeline, X_transformado):
    """Traduz as perguntas que a árvore fez para este imóvel em frases simples."""
    arvore = pipeline.named_steps["arvore"]
    nomes = pipeline.named_steps["preparo"].get_feature_names_out()
    t = arvore.tree_
    nos = arvore.decision_path(X_transformado).indices  # nós do caminho, da raiz até a folha

    passos = []
    for no in nos:
        if t.children_left[no] == -1:  # folha: fim do caminho
            continue
        nome = nomes[t.feature[no]]
        limite = float(t.threshold[no])
        foi_para_esquerda = X_transformado[0, t.feature[no]] <= limite  # esquerda = "sim, é <= limite"

        if nome == "area_m2":
            passos.append(f"Área {'≤' if foi_para_esquerda else '>'} {_num_br(limite)} m²")
        elif nome == "quartos":
            corte = int(np.floor(limite))
            passos.append(f"Até {corte} quartos" if foi_para_esquerda else f"{corte + 1} quartos ou mais")
        elif nome.startswith("bairro_"):
            bairro = nome.removeprefix("bairro_")
            passos.append(f"Bairro não é {bairro}" if foi_para_esquerda else f"Bairro é {bairro}")
        else:
            passos.append(f"{nome} {'≤' if foi_para_esquerda else '>'} {_num_br(limite)}")
    return passos


def resumir_caminho(pipeline, X_transformado):
    """
    Junta as perguntas do caminho em uma descrição do grupo (folha) onde o imóvel caiu.
    Ex.: ['Área entre 85 e 96,5 m²', 'Até 3 quartos', 'Bairro: Centro']
    """
    arvore = pipeline.named_steps["arvore"]
    nomes = pipeline.named_steps["preparo"].get_feature_names_out()
    t = arvore.tree_
    limites = {"area_m2": [-np.inf, np.inf], "quartos": [-np.inf, np.inf]}
    bairro_sim, bairros_nao = None, []

    for no in arvore.decision_path(X_transformado).indices:
        if t.children_left[no] == -1:
            continue
        nome, limite = nomes[t.feature[no]], float(t.threshold[no])
        esquerda = X_transformado[0, t.feature[no]] <= limite
        if nome in limites:
            if esquerda:
                limites[nome][1] = min(limites[nome][1], limite)
            else:
                limites[nome][0] = max(limites[nome][0], limite)
        elif nome.startswith("bairro_"):
            if esquerda:
                bairros_nao.append(nome.removeprefix("bairro_"))
            else:
                bairro_sim = nome.removeprefix("bairro_")

    resumo = []
    a_min, a_max = limites["area_m2"]
    if np.isfinite(a_min) and np.isfinite(a_max):
        resumo.append(f"Área entre {_num_br(a_min)} e {_num_br(a_max)} m²")
    elif np.isfinite(a_min):
        resumo.append(f"Área acima de {_num_br(a_min)} m²")
    elif np.isfinite(a_max):
        resumo.append(f"Área até {_num_br(a_max)} m²")

    q_min, q_max = limites["quartos"]
    q_ini = int(np.floor(q_min)) + 1 if np.isfinite(q_min) else None
    q_fim = int(np.floor(q_max)) if np.isfinite(q_max) else None
    if q_ini and q_fim:
        resumo.append(f"{q_ini} quarto(s)" if q_ini == q_fim else f"De {q_ini} a {q_fim} quartos")
    elif q_ini:
        resumo.append(f"{q_ini} quartos ou mais")
    elif q_fim:
        resumo.append(f"Até {q_fim} quarto(s)")

    if bairro_sim:
        resumo.append(f"Bairro: {bairro_sim}")
    elif bairros_nao:
        resumo.append("Bairro fora de: " + ", ".join(bairros_nao))
    return resumo


# ---------------------------------------------------------------------------
# Execução pelo terminal
# ---------------------------------------------------------------------------
def _profundidade(texto):
    return None if texto.lower() == "none" else int(texto)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treina a árvore de regressão e salva o modelo.")
    parser.add_argument("--max-depth", type=_profundidade, default=argparse.SUPPRESS,
                        help="profundidade máxima (número ou None)")
    parser.add_argument("--min-leaf", type=int, help="mínimo de imóveis por folha (padrão 5)")
    args = parser.parse_args()

    # Sem argumentos -> GridSearch. Com qualquer argumento -> parâmetros fixos.
    fixos = None
    if hasattr(args, "max_depth") or args.min_leaf is not None:
        fixos = {"max_depth": getattr(args, "max_depth", None), "min_samples_leaf": args.min_leaf or 5}

    pacote = treinar_completo(fixos)
    caminho = salvar_pacote(pacote)
    m = pacote["metricas"]
    print(f"Parâmetros: {pacote['parametros']}")
    print(f"MAE teste: R$ {m['mae']:,.0f} | MAPE: {m['mape']:.1%} | R²: {m['r2']:.3f}")
    print(f"MAE chutando a média: R$ {m['mae_baseline']:,.0f}")
    print(f"Faixa de erro: {pacote['faixa_relativa'][0]:+.1%} / {pacote['faixa_relativa'][1]:+.1%} "
          f"(cobriu {m['cobertura_faixa_teste']:.0%} do teste)")
    print(f"Modelo salvo em {caminho}")
