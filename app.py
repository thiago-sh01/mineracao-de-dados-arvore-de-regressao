"""
Site: Estimador de preço de imóvel em Itabuna-BA (Árvore de Regressão).

Rodar localmente:  streamlit run app.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.tree import plot_tree

import modelo as m

st.set_page_config(page_title="Quanto vale meu imóvel? | Itabuna", page_icon="🏠", layout="centered")


# ---------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------
def brl(valor):
    """350000 -> 'R$ 350.000' (texto puro, para tabelas)."""
    return f"R$ {valor:,.0f}".replace(",", ".")


def brl_md(valor):
    """Igual a brl(), mas com o $ escapado: no Markdown do Streamlit, '$...$' vira fórmula."""
    return brl(valor).replace("$", r"\$")


@st.cache_resource(show_spinner="Carregando o modelo...")
def carregar_modelo():
    """
    Carrega o modelo salvo (joblib) uma vez por servidor.
    Plano B: se o arquivo faltar ou vier de outra versão do scikit-learn, treina uma vez e guarda em cache.
    """
    try:
        return m.carregar_pacote(), None
    except Exception as erro:  # noqa: BLE001 - qualquer falha de leitura cai no plano B
        pacote = m.treinar_completo()
        try:
            m.salvar_pacote(pacote)
        except OSError:
            pass
        return pacote, f"O modelo salvo não pôde ser lido ({type(erro).__name__}) e foi re-treinado ao iniciar."


pacote, aviso_modelo = carregar_modelo()
met = pacote["metricas"]
area_min_treino, area_max_treino = pacote["faixa_treino"]["area_m2"]
quartos_max_treino = pacote["faixa_treino"]["quartos"][1]

# ---------------------------------------------------------------------------
# Cabeçalho
# ---------------------------------------------------------------------------
st.title("🏠 Quanto vale meu imóvel?")
st.caption(
    "Estimativa do preço de venda em Itabuna-BA a partir da área, dos quartos e do bairro. "
    "Projeto acadêmico de Mineração de Dados — **dados simulados**."
)
if aviso_modelo:
    st.info(aviso_modelo)

aba_estimar, aba_lote, aba_como = st.tabs(["Estimar preço", "Vários imóveis (CSV)", "Como funciona"])


# ---------------------------------------------------------------------------
# Aba 1 — um imóvel
# ---------------------------------------------------------------------------
def mostrar_resultado(imovel):
    r = m.prever(pacote, imovel)

    st.subheader("Resultado")
    col1, col2 = st.columns(2)
    col1.metric("Preço estimado", brl_md(r["preco_estimado"]))
    col2.metric("Preço por m²", brl_md(r["preco_estimado"] / imovel["area_m2"]))
    st.success(f"Faixa provável: **{brl_md(r['faixa_min'])} a {brl_md(r['faixa_max'])}**")
    st.caption(
        f"Nos testes, o preço real ficou dentro dessa faixa em {met['cobertura_faixa_teste']:.0%} dos imóveis. "
        f"Erro médio do modelo: {brl_md(met['mae'])} (cerca de {met['mape']:.0%} do preço)."
    )

    # Avisos de confiabilidade
    if not area_min_treino <= imovel["area_m2"] <= area_max_treino:
        st.warning(
            f"A área informada está fora da faixa dos dados de treino "
            f"({area_min_treino:.0f} a {area_max_treino:.0f} m²). A árvore não extrapola: "
            "ela usa o preço dos imóveis conhecidos mais próximos, então a estimativa é menos confiável."
        )
    if imovel["quartos"] > quartos_max_treino:
        st.warning(f"Nos dados de treino há no máximo {quartos_max_treino:.0f} quartos. A estimativa é menos confiável.")
    if imovel["area_m2"] / imovel["quartos"] < 15:
        st.warning("Combinação incomum: muitos quartos para pouca área. Confira os dados.")

    with st.expander("Por que esse valor? (caminho na árvore)", expanded=True):
        st.markdown("O imóvel caiu no grupo de imóveis com:")
        for item in r["resumo"]:
            st.markdown(f"- {item}")
        st.markdown(
            f"O preço estimado é a **média dos {r['imoveis_na_folha']} imóveis de treino** desse grupo (folha da árvore)."
        )
        st.markdown("**Perguntas feitas pela árvore, em ordem:**")
        st.markdown("\n".join(f"{i}. {passo}" for i, passo in enumerate(r["caminho"], 1)))

    with st.expander("Como o preço muda com a área (mesmo bairro e quartos)"):
        areas = np.arange(max(25, int(area_min_treino)), int(area_max_treino) + 1, 1)
        curva = m.prever_lote(
            pacote, pd.DataFrame({"area_m2": areas, "quartos": imovel["quartos"], "bairro": imovel["bairro"]})
        )
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.step(areas, curva["preco_estimado"] / 1000, where="post", label="Estimativa da árvore")
        ax.scatter([imovel["area_m2"]], [r["preco_estimado"] / 1000], color="red", zorder=3, label="Seu imóvel")
        ax.set(xlabel="Área (m²)", ylabel="Preço (R$ mil)")
        ax.grid(alpha=0.3)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "A curva sobe em degraus porque a árvore dá o mesmo preço para todos os imóveis da mesma folha. "
            "Pequenas quedas podem acontecer: cada folha é a média de um grupo diferente de imóveis."
        )


with aba_estimar:
    with st.form("form_imovel"):
        col1, col2 = st.columns(2)
        area = col1.number_input(
            "Área (m²)",
            min_value=float(m.LIMITES["area_m2"][0]),
            max_value=float(m.LIMITES["area_m2"][1]),
            value=80.0,
            step=5.0,
            help=f"Entre {m.LIMITES['area_m2'][0]} e {m.LIMITES['area_m2'][1]} m².",
        )
        quartos = col2.number_input(
            "Quartos",
            min_value=m.LIMITES["quartos"][0],
            max_value=m.LIMITES["quartos"][1],
            value=2,
            step=1,
        )
        bairro = st.selectbox("Bairro", pacote["bairros"], index=None, placeholder="Escolha o bairro")
        enviado = st.form_submit_button("Estimar preço", type="primary")

    if enviado:
        # Validação extra no servidor (o formulário já limita, mas não confiamos só nele)
        imovel, erros = m.validar_imovel(area, quartos, bairro, pacote["bairros"])
        if erros:
            st.error("Não foi possível estimar: " + "; ".join(erros) + ".")
        else:
            mostrar_resultado(imovel)


# ---------------------------------------------------------------------------
# Aba 2 — vários imóveis (CSV)
# ---------------------------------------------------------------------------
with aba_lote:
    st.markdown(
        "Envie um arquivo CSV com as colunas **area_m2**, **quartos** e **bairro**, um imóvel por linha. "
        "Linhas com problema não travam o resto: elas aparecem com o erro na coluna *status*."
    )
    exemplo = pd.DataFrame(
        {"area_m2": [65, 120, 45, 300], "quartos": [2, 3, 1, 4], "bairro": ["Centro", "Jardim Vitória", "Mangabinha", "Góes Calmon"]}
    )
    st.download_button(
        "Baixar CSV de exemplo", exemplo.to_csv(index=False).encode("utf-8"), "exemplo_imoveis.csv", "text/csv"
    )
    arquivo = st.file_uploader("Arquivo CSV", type=["csv"])

    if arquivo is not None:
        try:
            tabela = m.estimar_tabela(pacote, m.ler_csv(arquivo.getvalue()))
        except Exception as erro:  # noqa: BLE001 - qualquer arquivo ruim vira mensagem amigável
            st.error(f"Não foi possível ler o arquivo: {erro}.")
        else:
            ok = tabela["status"].eq("ok")
            st.write(f"**{ok.sum()}** imóveis estimados · **{(~ok).sum()}** com erro")
            exibir = tabela.copy()
            for coluna in ("preco_estimado", "faixa_min", "faixa_max"):
                exibir[coluna] = exibir[coluna].map(lambda v: brl(v) if pd.notna(v) else "—")
            st.dataframe(exibir, hide_index=True)
            st.download_button(
                "Baixar resultado (CSV)",
                tabela.round(0).to_csv(index=False).encode("utf-8"),
                "precos_estimados.csv",
                "text/csv",
            )


# ---------------------------------------------------------------------------
# Aba 3 — como funciona
# ---------------------------------------------------------------------------
with aba_como:
    st.subheader("A técnica: Árvore de Regressão")
    st.markdown(
        "A árvore faz uma sequência de perguntas de sim ou não sobre o imóvel "
        "(por exemplo: *a área passa de 100 m²? o bairro é o Centro?*) até chegar a um grupo de imóveis parecidos, "
        "chamado **folha**. O preço estimado é a **média de preço** dos imóveis de treino daquela folha. "
        "As perguntas são escolhidas automaticamente para separar os imóveis em grupos com preços o mais "
        "parecidos possível."
    )

    st.subheader("Os dados")
    st.warning(
        "Os dados são **simulados**: foram gerados por um script (`gerar_dados.py`), não vêm de anúncios reais."
    )
    rel = pacote["relatorio_limpeza"]
    st.markdown(
        f"""
- **{rel['linhas_iniciais']} imóveis** gerados com regras realistas: cada bairro tem um preço base do m²,
  imóveis maiores pagam um pouco menos por m², mais quartos valorizam e há um ruído de cerca de 10%.
- O script também cria imperfeições de propósito, para o código tratar:
  - {rel['duplicadas_removidas']} linhas duplicadas removidas;
  - nomes de bairro padronizados ({rel['bairros_padronizados']});
  - {rel['sem_preco_removidas']} linhas sem preço removidas;
  - {rel['valores_impossiveis_removidos']} valores impossíveis removidos (ex.: área 0 ou com um zero a mais);
  - valores ausentes de área, quartos e bairro preenchidos pela mediana ou pelo valor mais frequente do treino.
- Sobraram **{pacote['n_linhas']} imóveis**: {pacote['n_treino']} para treino (80%) e {pacote['n_teste']} para teste (20%).
"""
    )

    st.subheader("Treino e resultado")
    p = pacote["parametros"]
    st.markdown(
        f"Os parâmetros foram escolhidos por **validação cruzada (5 partes)** testando várias combinações: "
        f"profundidade máxima **{p['max_depth']}** e no mínimo **{p['min_samples_leaf']} imóveis por folha**."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Erro médio (MAE)", brl_md(met["mae"]), help="Em média, quanto a estimativa erra para mais ou para menos.")
    c2.metric("Erro percentual (MAPE)", f"{met['mape']:.1%}")
    c3.metric("R²", f"{met['r2']:.2f}", help="Quanto da variação de preço o modelo explica (1 = tudo).")
    melhora = 1 - met["mae"] / met["mae_baseline"]
    st.markdown(
        f"- Chutar sempre o preço médio erraria em média **{brl_md(met['mae_baseline'])}**: "
        f"a árvore erra **{melhora:.0%} menos**.\n"
        f"- A faixa provável (percentis 10 e 90 do erro relativo, medidos por validação cruzada) "
        f"cobriu **{met['cobertura_faixa_teste']:.0%}** dos imóveis de teste.\n"
        f"- Métricas medidas no conjunto de **teste**, que o modelo nunca viu no treino."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        real = np.array(pacote["teste_real"]) / 1000
        previsto = np.array(pacote["teste_previsto"]) / 1000
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.scatter(real, previsto, s=10, alpha=0.6)
        limite = max(real.max(), previsto.max())
        ax.plot([0, limite], [0, limite], "r--", linewidth=1, label="Previsão perfeita")
        ax.set(xlabel="Preço real (R$ mil)", ylabel="Preço previsto (R$ mil)", title="Real x previsto (teste)")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
    with col_b:
        imp = pd.DataFrame(
            {"Variável": ["Área", "Bairro", "Quartos"], "chave": ["area_m2", "bairro", "quartos"]}
        ).assign(Importância=lambda d: d["chave"].map(pacote["importancias"]))
        st.markdown("**O que mais pesa no preço**")
        st.bar_chart(imp, x="Variável", y="Importância", horizontal=True)

    st.markdown("**Topo da árvore** (os 3 primeiros níveis; *value* = preço médio do grupo)")
    fig, ax = plt.subplots(figsize=(16, 6))
    plot_tree(
        pacote["pipeline"].named_steps["arvore"],
        max_depth=2,
        feature_names=pacote["pipeline"].named_steps["preparo"].get_feature_names_out(),
        filled=True,
        impurity=False,
        precision=1,
        fontsize=9,
        ax=ax,
    )
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Limitações")
    st.markdown(
        "- Os dados são simulados: os valores servem para demonstrar a técnica, não para negociar um imóvel.\n"
        "- A árvore **não extrapola**: acima da maior área do treino, o preço para de crescer.\n"
        "- O preço muda em **degraus**: imóveis na mesma folha recebem o mesmo valor.\n"
        "- Só usa área, quartos e bairro. Vagas, conservação, andar e tipo (casa ou apartamento) ficam de fora.\n"
        "- Bairros fora da lista não são aceitos, porque o modelo nunca viu esses dados."
    )
    st.caption(
        f"Modelo treinado em {pacote['treinado_em']} com scikit-learn {pacote['versao_sklearn']}. "
        "Uso de IA declarado no README do repositório."
    )
