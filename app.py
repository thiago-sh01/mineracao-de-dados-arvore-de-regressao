"""
Site: Estimador de preço de imóvel em Itabuna-BA (Árvore de Regressão).

Rodar localmente:  streamlit run app.py

A lógica do modelo fica toda em modelo.py. Este arquivo cuida só da interface.
Cores e fontes: .streamlit/config.toml (tema) + o CSS logo abaixo.
"""

import base64
from datetime import datetime

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.tree import plot_tree

import modelo as m

st.set_page_config(page_title="Quanto vale meu imóvel? | Itabuna", page_icon="🏠", layout="wide")

# ---------------------------------------------------------------------------
# Identidade visual
# ---------------------------------------------------------------------------
MATA = "#0C3B2E"       # verde profundo: topo da página e textos fortes
ESMERALDA = "#0A7D55"  # cor principal: botões e linhas dos gráficos
OURO = "#F2A900"       # destaque: faixa de preço e "seu imóvel"
TINTA = "#10221B"      # texto
SUAVE = "#5B6B64"      # texto secundário
LINHA = "#D5E0DA"      # bordas

# Desenho do topo: uma árvore de decisão estilizada (a técnica do projeto).
# Vai como imagem de fundo no CSS, porque o st.html remove tags <svg>.
ARVORE_SVG = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 330 150" width="330" height="150" fill="none">
<g stroke="#2E6B57" stroke-width="2">
<path d="M165 22 V46 H85 V70 M165 46 H245 V70"/>
<path d="M85 82 V100 H45 V122 M85 100 H125 V122"/>
<path d="M245 82 V100 H205 V122 M245 100 H285 V122"/>
</g>
<rect x="147" y="8" width="36" height="16" rx="8" fill="#2E6B57"/>
<rect x="67" y="68" width="36" height="16" rx="8" fill="#2E6B57"/>
<rect x="227" y="68" width="36" height="16" rx="8" fill="#2E6B57"/>
<circle cx="45" cy="130" r="9" fill="#2E6B57"/>
<circle cx="125" cy="130" r="9" fill="#2E6B57"/>
<circle cx="205" cy="130" r="9" fill="{OURO}"/>
<circle cx="285" cy="130" r="9" fill="#2E6B57"/>
</svg>"""
ARVORE_B64 = base64.b64encode(ARVORE_SVG.encode("utf-8")).decode("ascii")

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@500..800&family=Figtree:wght@400;500;600;700&display=swap');

[data-testid="stMainBlockContainer"] {{ max-width: 1160px; padding-top: 5rem; }}

/* Topo */
.hero {{
  position: relative; overflow: hidden;
  background: {MATA}; border-radius: 22px;
  padding: 44px 48px 40px; margin-bottom: 8px;
}}
.hero h1 {{
  font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800;
  font-size: 3.2rem; line-height: 1.02; letter-spacing: -0.025em;
  color: #F3F6F4; margin: 0 0 14px; padding: 0; max-width: 620px;
}}
.hero p {{ color: #C9DAD2; font-size: 1.1rem; line-height: 1.55; margin: 0; max-width: 560px; }}
.hero .hero-nota {{ color: #8FB3A3; font-size: 0.9rem; margin-top: 18px; }}
.hero {{ background-image: url("data:image/svg+xml;base64,{ARVORE_B64}"); background-repeat: no-repeat;
  background-position: right 40px bottom 30px; background-size: 330px auto; }}

/* Laudo: o resultado da estimativa */
.laudo {{
  background: #FFFFFF; border: 1px solid {LINHA}; border-radius: 18px;
  padding: 30px 34px 26px;
  box-shadow: 0 18px 40px -24px rgba(12, 59, 46, 0.45);
}}
.laudo-imovel {{ color: {SUAVE}; font-size: 0.98rem; margin: 0 0 6px; }}
.laudo-preco {{
  font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800;
  font-size: 3.6rem; line-height: 1.05; letter-spacing: -0.03em; color: {MATA};
}}
.regua-bloco {{ margin: 26px 0 8px; }}
.regua {{ position: relative; height: 16px; border-radius: 999px; background: #E8EFEB; }}
.regua-faixa {{ position: absolute; left: 6%; right: 6%; top: 0; bottom: 0; border-radius: 999px; background: {OURO}; }}
.regua-marca {{
  position: absolute; top: -9px; width: 6px; height: 34px; border-radius: 3px;
  background: {MATA}; transform: translateX(-50%); box-shadow: 0 0 0 3px #FFFFFF;
}}
.regua-rotulos {{ display: flex; justify-content: space-between; margin: 12px 6% 0; }}
.regua-rotulos div {{ display: flex; flex-direction: column; }}
.regua-rotulos div:last-child {{ text-align: right; }}
.regua-valor {{ font-weight: 700; color: {TINTA}; font-size: 1.05rem; }}
.regua-legenda {{ color: {SUAVE}; font-size: 0.85rem; }}
.laudo-nota {{ color: {SUAVE}; font-size: 0.92rem; margin: 14px 0 0; line-height: 1.5; }}
.fatos {{ display: grid; grid-template-columns: repeat(3, 1fr); margin-top: 22px; border-top: 1px solid {LINHA}; }}
.fatos div {{ padding: 16px 14px 4px; border-left: 1px solid {LINHA}; }}
.fatos div:first-child {{ border-left: none; padding-left: 0; }}
.fato-valor {{ display: block; font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.35rem; color: {TINTA}; }}
.fato-rotulo {{ display: block; color: {SUAVE}; font-size: 0.85rem; line-height: 1.35; margin-top: 2px; }}

/* Estado vazio */
.laudo.vazio {{ box-shadow: none; border-style: dashed; }}
.vazio .vazio-titulo {{ font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.6rem; color: {MATA}; margin: 0 0 8px; }}
.vazio p {{ color: {SUAVE}; line-height: 1.55; margin: 0; }}
.vazio .regua-faixa {{ background: #DCE6E0; }}
.vazio .regua-marca {{ background: #B9C9C0; }}

/* Caminho na árvore */
.chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 2px 0 18px; }}
.chip {{ background: #E7F3ED; color: {MATA}; border-radius: 999px; padding: 6px 14px; font-size: 0.92rem; font-weight: 600; }}
ol.caminho {{ list-style: none; counter-reset: passo; margin: 0; padding: 0; }}
ol.caminho li {{ counter-increment: passo; position: relative; padding: 0 0 14px 44px; color: {TINTA}; line-height: 1.5; }}
ol.caminho li::before {{
  content: counter(passo); position: absolute; left: 0; top: -1px;
  width: 28px; height: 28px; border-radius: 50%; background: #FFFFFF;
  border: 2px solid {ESMERALDA}; color: {ESMERALDA}; font-weight: 700; font-size: 0.8rem;
  display: flex; align-items: center; justify-content: center;
}}
ol.caminho li::after {{ content: ''; position: absolute; left: 14px; top: 28px; bottom: 0; width: 2px; background: #CFE3D8; }}
ol.caminho li.folha::before {{ content: '✓'; background: {OURO}; border-color: {OURO}; color: {MATA}; }}
ol.caminho li.folha::after {{ display: none; }}
ol.caminho li.folha {{ font-weight: 600; }}

/* Ficha técnica (aba Como funciona) */
.ficha {{ display: grid; grid-template-columns: repeat(4, 1fr); background: #FFFFFF; border: 1px solid {LINHA}; border-radius: 16px; margin: 8px 0 12px; }}
.ficha div {{ padding: 22px 24px; border-left: 1px solid {LINHA}; }}
.ficha div:first-child {{ border-left: none; }}
.ficha-valor {{ display: block; font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 2rem; color: {MATA}; letter-spacing: -0.02em; }}
.ficha-rotulo {{ display: block; color: {SUAVE}; font-size: 0.9rem; line-height: 1.4; margin-top: 4px; }}

.resumo-lote {{ display: flex; gap: 10px; margin: 6px 0 14px; }}
.resumo-lote span {{ border-radius: 999px; padding: 6px 14px; font-weight: 600; font-size: 0.92rem; }}
.resumo-ok {{ background: #E7F3ED; color: {MATA}; }}
.resumo-erro {{ background: #FDECEC; color: #9E303B; }}

.rodape {{ border-top: 1px solid {LINHA}; margin-top: 48px; padding: 22px 0 8px; color: {SUAVE}; font-size: 0.88rem; line-height: 1.6; }}

@media (max-width: 1100px) {{
  .hero {{ background-image: none; }}
}}

@media (max-width: 760px) {{
  .hero {{ padding: 30px 24px; }}
  .hero h1 {{ font-size: 2.3rem; }}
  .hero {{ background-image: none; }}
  .laudo {{ padding: 24px 20px; }}
  .laudo-preco {{ font-size: 2.7rem; }}
  .ficha {{ grid-template-columns: repeat(2, 1fr); }}
  .ficha div:nth-child(3) {{ border-left: none; }}
  .ficha div:nth-child(n+3) {{ border-top: 1px solid {LINHA}; }}
}}
</style>
"""

# ---------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------
def brl(valor):
    """350000 -> 'R$ 350.000' (texto puro, para tabelas)."""
    return f"R$ {valor:,.0f}".replace(",", ".")


def brl_html(valor):
    """Igual a brl(), com espaço que não quebra linha (para os blocos em HTML)."""
    return brl(valor).replace(" ", "&nbsp;")


def brl_md(valor):
    """Igual a brl(), mas com o $ escapado: no Markdown do Streamlit, '$...$' vira fórmula."""
    return brl(valor).replace("$", r"\$")


def mil(n):
    """1180 -> '1.180'"""
    return f"{n:,}".replace(",", ".")


def num_br(valor, casas=1):
    return f"{valor:.{casas}f}".replace(".", ",")


def pct_br(valor, casas=0):
    return f"{valor * 100:.{casas}f}%".replace(".", ",")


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

st.html(CSS)

# ---------------------------------------------------------------------------
# Topo
# ---------------------------------------------------------------------------
st.html(
    f"""
<section class="hero">
  <h1>Quanto vale meu imóvel?</h1>
  <p>Informe a área, os quartos e o bairro. Uma árvore de regressão treinada com
  {mil(pacote['n_treino'])} imóveis de Itabuna-BA estima o preço de venda e a faixa provável.</p>
  <p class="hero-nota">Projeto acadêmico de Mineração de Dados (UNEX). Os dados de treino são simulados.</p>
</section>
"""
)
if aviso_modelo:
    st.info(aviso_modelo)

aba_estimar, aba_lote, aba_como = st.tabs(["Avaliar um imóvel", "Avaliar vários (CSV)", "Como funciona"])


# ---------------------------------------------------------------------------
# Aba 1 — um imóvel
# ---------------------------------------------------------------------------
def laudo_html(imovel, r):
    """O cartão principal: preço, faixa provável e três fatos de apoio."""
    baixo, alto = r["faixa_min"], r["faixa_max"]
    posicao = 6 + 88 * (r["preco_estimado"] - baixo) / (alto - baixo)  # a faixa ocupa de 6% a 94% da régua
    quartos = "1 quarto" if imovel["quartos"] == 1 else f"{imovel['quartos']} quartos"
    return f"""
<div class="laudo">
  <p class="laudo-imovel">{num_br(imovel['area_m2'], 0)} m², {quartos}, {imovel['bairro']}</p>
  <div class="laudo-preco">{brl_html(r['preco_estimado'])}</div>
  <div class="regua-bloco">
    <div class="regua">
      <div class="regua-faixa"></div>
      <div class="regua-marca" style="left:{posicao:.1f}%"></div>
    </div>
    <div class="regua-rotulos">
      <div><span class="regua-valor">{brl_html(baixo)}</span><span class="regua-legenda">mínimo provável</span></div>
      <div><span class="regua-valor">{brl_html(alto)}</span><span class="regua-legenda">máximo provável</span></div>
    </div>
  </div>
  <p class="laudo-nota">Nos testes, o preço real ficou dentro dessa faixa em {pct_br(met['cobertura_faixa_teste'])} dos imóveis.</p>
  <div class="fatos">
    <div><span class="fato-valor">{brl_html(r['preco_estimado'] / imovel['area_m2'])}</span><span class="fato-rotulo">por m²</span></div>
    <div><span class="fato-valor">{r['imoveis_na_folha']} imóveis</span><span class="fato-rotulo">de treino no mesmo grupo da árvore</span></div>
    <div><span class="fato-valor">± {brl_html(met['mae'])}</span><span class="fato-rotulo">erro médio do modelo ({pct_br(met['mape'], 1)})</span></div>
  </div>
</div>
"""


LAUDO_VAZIO = """
<div class="laudo vazio">
  <p class="vazio-titulo">A estimativa aparece aqui</p>
  <p>Preencha os três campos e clique em <b>Calcular estimativa</b>. Você vê o preço,
  a faixa provável e o caminho que a árvore seguiu até o valor.</p>
  <div class="regua-bloco">
    <div class="regua"><div class="regua-faixa"></div><div class="regua-marca" style="left:50%"></div></div>
  </div>
</div>
"""


def grafico_curva(imovel, r):
    """Preço estimado para cada área, mantendo bairro e quartos: mostra os degraus da árvore."""
    areas = np.arange(max(25, int(area_min_treino)), int(area_max_treino) + 1, 1)
    curva = m.prever_lote(
        pacote, pd.DataFrame({"area_m2": areas, "quartos": imovel["quartos"], "bairro": imovel["bairro"]})
    )
    dados = pd.DataFrame({"area": areas, "preco": curva["preco_estimado"].to_numpy() / 1000})
    eixo_x = alt.X("area:Q", title="Área (m²)", axis=alt.Axis(format="d"))
    eixo_y = alt.Y("preco:Q", title="Preço estimado (R$ mil)", axis=alt.Axis(format="d"))
    dica = [alt.Tooltip("area:Q", title="Área (m²)"), alt.Tooltip("preco:Q", title="R$ mil", format=".0f")]
    base = alt.Chart(dados).encode(x=eixo_x, y=eixo_y, tooltip=dica)
    area = base.mark_area(interpolate="step-after", color=ESMERALDA, opacity=0.08)
    linha = base.mark_line(interpolate="step-after", color=ESMERALDA, strokeWidth=2.5)
    seu = pd.DataFrame({"area": [imovel["area_m2"]], "preco": [r["preco_estimado"] / 1000]})
    ponto = (
        alt.Chart(seu)
        .mark_point(filled=True, size=220, color=OURO, stroke=MATA, strokeWidth=2, opacity=1)
        .encode(x=eixo_x, y=eixo_y, tooltip=dica)
    )
    return (area + linha + ponto).properties(height=280)


def mostrar_resultado(imovel):
    r = m.prever(pacote, imovel)
    st.html(laudo_html(imovel, r))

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

    with st.expander("Por que esse valor? (caminho na árvore)", icon=":material/account_tree:"):
        chips = "".join(f'<span class="chip">{item}</span>' for item in r["resumo"])
        passos = "".join(f"<li>{passo}</li>" for passo in r["caminho"])
        st.html(
            f"""
<p style="margin:0 0 10px;color:{SUAVE}">O imóvel caiu no grupo (folha) com:</p>
<div class="chips">{chips}</div>
<p style="margin:0 0 14px;color:{SUAVE}">Perguntas que a árvore fez, em ordem:</p>
<ol class="caminho">{passos}
  <li class="folha">Preço estimado = média dos {r['imoveis_na_folha']} imóveis de treino desse grupo: {brl_html(r['preco_estimado'])}</li>
</ol>
"""
        )

    with st.expander("Como o preço muda com a área", icon=":material/show_chart:"):
        st.altair_chart(grafico_curva(imovel, r), width="stretch")
        st.caption(
            "Mesmo bairro e mesmo número de quartos. A linha sobe em degraus porque a árvore dá o mesmo "
            "preço a todos os imóveis da mesma folha. Pequenas quedas podem acontecer: cada folha é a média "
            "de um grupo diferente de imóveis."
        )


with aba_estimar:
    col_form, col_laudo = st.columns([5, 7], gap="large")

    with col_form:
        with st.container(border=True):
            st.markdown("#### Dados do imóvel")
            with st.form("form_imovel", border=False):
                area = st.number_input(
                    "Área construída (m²)",
                    min_value=float(m.LIMITES["area_m2"][0]),
                    max_value=float(m.LIMITES["area_m2"][1]),
                    value=80.0,
                    step=5.0,
                    format="%.0f",
                    help=f"Entre {m.LIMITES['area_m2'][0]} e {m.LIMITES['area_m2'][1]} m².",
                )
                quartos = st.number_input(
                    "Quartos",
                    min_value=m.LIMITES["quartos"][0],
                    max_value=m.LIMITES["quartos"][1],
                    value=2,
                    step=1,
                )
                bairro = st.selectbox("Bairro", pacote["bairros"], index=None, placeholder="Escolha o bairro")
                enviado = st.form_submit_button(
                    "Calcular estimativa", type="primary", icon=":material/calculate:", width="stretch"
                )

        if enviado:
            # Validação extra no servidor (o formulário já limita, mas não confiamos só nele)
            imovel, erros = m.validar_imovel(area, quartos, bairro, pacote["bairros"])
            st.session_state["imovel"] = imovel
            if erros:
                st.error("Não foi possível estimar: " + "; ".join(erros) + ".")

    with col_laudo:
        if st.session_state.get("imovel"):
            mostrar_resultado(st.session_state["imovel"])
        else:
            st.html(LAUDO_VAZIO)


# ---------------------------------------------------------------------------
# Aba 2 — vários imóveis (CSV)
# ---------------------------------------------------------------------------
with aba_lote:
    col_texto, col_upload = st.columns([5, 7], gap="large")
    with col_texto:
        st.markdown("#### Avalie uma lista de imóveis")
        st.markdown(
            "Envie um arquivo CSV com as colunas **area_m2**, **quartos** e **bairro**, um imóvel por linha. "
            "Linhas com problema não travam o resto: elas aparecem com o motivo na coluna *status*."
        )
        exemplo = pd.DataFrame(
            {
                "area_m2": [65, 120, 45, 300],
                "quartos": [2, 3, 1, 4],
                "bairro": ["Centro", "Jardim Vitória", "Mangabinha", "Góes Calmon"],
            }
        )
        st.download_button(
            "Baixar CSV de exemplo",
            exemplo.to_csv(index=False).encode("utf-8"),
            "exemplo_imoveis.csv",
            "text/csv",
            icon=":material/download:",
        )
    with col_upload:
        arquivo = st.file_uploader("Arquivo CSV", type=["csv"])

    if arquivo is not None:
        try:
            tabela = m.estimar_tabela(pacote, m.ler_csv(arquivo.getvalue()))
        except Exception as erro:  # noqa: BLE001 - qualquer arquivo ruim vira mensagem amigável
            st.error(f"Não foi possível ler o arquivo: {erro}.")
        else:
            ok = tabela["status"].eq("ok")
            st.html(
                f'<div class="resumo-lote"><span class="resumo-ok">{ok.sum()} imóveis estimados</span>'
                f'<span class="resumo-erro">{(~ok).sum()} com erro</span></div>'
            )
            exibir = tabela.copy()
            for coluna in ("preco_estimado", "faixa_min", "faixa_max"):
                exibir[coluna] = exibir[coluna].map(lambda v: brl(v) if pd.notna(v) else "—")
            exibir = exibir.rename(
                columns={
                    "area_m2": "Área (m²)",
                    "quartos": "Quartos",
                    "bairro": "Bairro",
                    "preco_estimado": "Preço estimado",
                    "faixa_min": "Mínimo provável",
                    "faixa_max": "Máximo provável",
                    "status": "Status",
                }
            )
            st.dataframe(exibir, hide_index=True)
            st.download_button(
                "Baixar resultado (CSV)",
                tabela.round(0).to_csv(index=False).encode("utf-8"),
                "precos_estimados.csv",
                "text/csv",
                type="primary",
                icon=":material/download:",
            )


# ---------------------------------------------------------------------------
# Aba 3 — como funciona
# ---------------------------------------------------------------------------
with aba_como:
    st.markdown("### A técnica: Árvore de Regressão")
    st.markdown(
        "A árvore faz uma sequência de perguntas de sim ou não sobre o imóvel "
        "(por exemplo: *a área passa de 100 m²? o bairro é o Centro?*) até chegar a um grupo de imóveis parecidos, "
        "chamado **folha**. O preço estimado é a **média de preço** dos imóveis de treino daquela folha. "
        "As perguntas são escolhidas automaticamente para separar os imóveis em grupos com preços o mais "
        "parecidos possível."
    )

    st.markdown("### Resultado no teste")
    st.html(
        f"""
<div class="ficha">
  <div><span class="ficha-valor">{brl_html(met['mae'])}</span><span class="ficha-rotulo">erro médio por imóvel (MAE)</span></div>
  <div><span class="ficha-valor">{pct_br(met['mape'], 1)}</span><span class="ficha-rotulo">erro médio em relação ao preço (MAPE)</span></div>
  <div><span class="ficha-valor">{num_br(met['r2'], 2)}</span><span class="ficha-rotulo">R²: parte da variação de preço que o modelo explica</span></div>
  <div><span class="ficha-valor">{pct_br(met['cobertura_faixa_teste'])}</span><span class="ficha-rotulo">preços reais dentro da faixa provável</span></div>
</div>
"""
    )
    melhora = 1 - met["mae"] / met["mae_baseline"]
    p = pacote["parametros"]
    st.markdown(
        f"Métricas medidas em **{pacote['n_teste']} imóveis de teste**, que o modelo nunca viu no treino. "
        f"Chutar sempre o preço médio erraria em média **{brl_md(met['mae_baseline'])}**: a árvore erra "
        f"**{pct_br(melhora)} menos**. Os parâmetros foram escolhidos por validação cruzada (5 partes): "
        f"profundidade máxima **{p['max_depth']}** e no mínimo **{p['min_samples_leaf']} imóveis por folha**. "
        "A faixa provável usa os percentis 10 e 90 do erro relativo, medidos por validação cruzada no treino."
    )

    col_a, col_b = st.columns([3, 2], gap="large")
    with col_a:
        st.markdown("**Real × previsto no teste**")
        real = np.array(pacote["teste_real"]) / 1000
        previsto = np.array(pacote["teste_previsto"]) / 1000
        limite = float(max(real.max(), previsto.max()))
        pontos = (
            alt.Chart(pd.DataFrame({"real": real, "previsto": previsto}))
            .mark_circle(size=46, color=ESMERALDA, opacity=0.55)
            .encode(
                x=alt.X("real:Q", title="Preço real (R$ mil)", axis=alt.Axis(format="d")),
                y=alt.Y("previsto:Q", title="Preço previsto (R$ mil)", axis=alt.Axis(format="d")),
                tooltip=[
                    alt.Tooltip("real:Q", title="Real (R$ mil)", format=".0f"),
                    alt.Tooltip("previsto:Q", title="Previsto (R$ mil)", format=".0f"),
                ],
            )
        )
        diagonal = (
            alt.Chart(pd.DataFrame({"real": [0, limite], "previsto": [0, limite]}))
            .mark_line(color=OURO, strokeDash=[6, 4], strokeWidth=2.5)
            .encode(x="real:Q", y="previsto:Q")
        )
        st.altair_chart((diagonal + pontos).properties(height=320), width="stretch")
        st.caption("Quanto mais perto da linha tracejada, mais certa a previsão.")
    with col_b:
        st.markdown("**O que mais pesa no preço**")
        nomes = {"area_m2": "Área", "bairro": "Bairro", "quartos": "Quartos"}
        imp = pd.DataFrame(
            {"variavel": [nomes[k] for k in pacote["importancias"]], "valor": list(pacote["importancias"].values())}
        )
        barras = (
            alt.Chart(imp)
            .mark_bar(color=ESMERALDA, cornerRadiusEnd=6, height=34)
            .encode(
                y=alt.Y("variavel:N", sort="-x", title=None),
                x=alt.X("valor:Q", title="Importância", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                tooltip=[alt.Tooltip("variavel:N", title="Variável"), alt.Tooltip("valor:Q", title="Importância", format=".0%")],
            )
        )
        rotulos = barras.mark_text(align="left", dx=8, color=TINTA, fontWeight=600).encode(
            text=alt.Text("valor:Q", format=".0%")
        )
        st.altair_chart((barras + rotulos).properties(height=200), width="stretch")
        st.caption("Quartos pesa pouco porque a área já carrega quase a mesma informação.")

    st.markdown("### Topo da árvore")
    st.caption("Os 3 primeiros níveis. *value* é o preço médio do grupo; *samples*, quantos imóveis de treino chegaram ali.")
    fig, ax = plt.subplots(figsize=(15, 6.5))
    caixas = plot_tree(
        pacote["pipeline"].named_steps["arvore"],
        max_depth=2,
        feature_names=pacote["pipeline"].named_steps["preparo"].get_feature_names_out(),
        filled=False,
        impurity=False,
        rounded=True,
        precision=1,
        fontsize=12,
        ax=ax,
    )
    for caixa in caixas:
        caixa.set_color(TINTA)
        moldura = caixa.get_bbox_patch()
        if moldura is not None:
            moldura.set_facecolor("#FFFFFF")
            moldura.set_edgecolor(ESMERALDA)
            moldura.set_linewidth(1.4)
        if caixa.arrow_patch is not None:
            caixa.arrow_patch.set_color("#8FB3A3")
    fig.patch.set_alpha(0)
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### Os dados")
    rel = pacote["relatorio_limpeza"]
    st.warning(
        "Os dados são **simulados**: foram gerados por um script (`gerar_dados.py`), não vêm de anúncios reais."
    )
    st.markdown(
        f"""
- **{mil(rel['linhas_iniciais'])} imóveis** gerados com regras realistas: cada bairro tem um preço base do m²,
  imóveis maiores pagam um pouco menos por m², mais quartos valorizam e há um ruído de cerca de 10%.
- O script também cria imperfeições de propósito, para o código tratar:
  - {rel['duplicadas_removidas']} linhas duplicadas removidas;
  - nomes de bairro padronizados ({rel['bairros_padronizados']});
  - {rel['sem_preco_removidas']} linhas sem preço removidas;
  - {rel['valores_impossiveis_removidos']} valores impossíveis removidos (ex.: área 0 ou com um zero a mais);
  - valores ausentes de área, quartos e bairro preenchidos pela mediana ou pelo valor mais frequente do treino.
- Sobraram **{mil(pacote['n_linhas'])} imóveis**: {mil(pacote['n_treino'])} para treino (80%) e {pacote['n_teste']} para teste (20%).
"""
    )

    st.markdown("### Limitações")
    st.markdown(
        "- Os dados são simulados: os valores servem para demonstrar a técnica, não para negociar um imóvel.\n"
        "- A árvore **não extrapola**: acima da maior área do treino, o preço para de crescer.\n"
        "- O preço muda em **degraus**: imóveis na mesma folha recebem o mesmo valor.\n"
        "- Só usa área, quartos e bairro. Vagas, conservação, andar e tipo (casa ou apartamento) ficam de fora.\n"
        "- Bairros fora da lista não são aceitos, porque o modelo nunca viu esses dados."
    )


# ---------------------------------------------------------------------------
# Rodapé
# ---------------------------------------------------------------------------
treinado = datetime.fromisoformat(pacote["treinado_em"]).strftime("%d/%m/%Y")
st.html(
    f"""
<footer class="rodape">
  Projeto acadêmico de Mineração de Dados, UNEX, 2026. Desenvolvido por Thiago Sanches Hohlenwerger
  e Eveny Castro de Almeida.<br>
  Modelo treinado em {treinado} com scikit-learn {pacote['versao_sklearn']}. Uso de IA declarado no README do repositório.
</footer>
"""
)
