"""
Gera o dataset SIMULADO de imóveis à venda em Itabuna-BA.

Os dados NÃO são reais. Eles foram gerados com regras que imitam o mercado:

1. Bairro: sorteado com pesos (bairros maiores aparecem mais).
2. Quartos: 1 a 5, com 2 e 3 quartos sendo os mais comuns.
3. Área (m²): depende dos quartos -> 18 + quartos x (20 a 32 m²) + ruído normal (dp 8 m²).
   10% dos imóveis são "casas grandes" e recebem área x 1,3 a 1,8.
   A área final fica entre 25 e 500 m².
4. Preço do m²: cada bairro tem um preço base (tabela BAIRROS abaixo, valores ilustrativos).
   - Economia de escala: imóveis maiores pagam um pouco menos por m² -> (área / 80) ^ -0,12
   - Quartos: +4% por quarto acima de 2 (e -4% para 1 quarto)
   - Alto padrão: área > 180 m² em bairro com m² >= R$ 4.500 ganha +12%
5. Preço = área x preço do m² x fatores x ruído.
   O ruído é multiplicativo (lognormal, ~10%), porque imóveis iguais não custam exatamente igual.
6. Preço arredondado para o milhar.

Para o código de preparação ter o que tratar, o script também insere imperfeições comuns:
- valores ausentes em área (3%), quartos (2%), bairro (2%) e preço (1%);
- nomes de bairro com grafia diferente ("centro", " CENTRO ", "Goes Calmon");
- erros de digitação na área (um zero a mais, ou área 0);
- linhas duplicadas.

Uso:  python gerar_dados.py
Saída: dados/imoveis_itabuna.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEMENTE = 42          # mesma semente -> mesmo dataset sempre
N_IMOVEIS = 1500      # o trabalho pede no mínimo 300 linhas

# Preço base do m² (R$) e peso de cada bairro no sorteio.
# Valores ILUSTRATIVOS: ajuste para refletir melhor a cidade, se quiserem.
BAIRROS = {
    #  bairro           (preço m², peso)
    "Jardim Vitória": (5200, 0.10),
    "Góes Calmon":    (4800, 0.10),
    "Centro":         (4300, 0.14),
    "Zildolândia":    (3800, 0.10),
    "Pontalzinho":    (3400, 0.09),
    "Conceição":      (3100, 0.11),
    "São Caetano":    (2700, 0.11),
    "Fátima":         (2500, 0.08),
    "Mangabinha":     (2300, 0.09),
    "Nova Itabuna":   (2000, 0.08),
}

CAMINHO_SAIDA = Path(__file__).parent / "dados" / "imoveis_itabuna.csv"


def gerar(n=N_IMOVEIS, semente=SEMENTE):
    rng = np.random.default_rng(semente)

    nomes = list(BAIRROS)
    preco_m2_base = np.array([BAIRROS[b][0] for b in nomes])
    pesos = np.array([BAIRROS[b][1] for b in nomes])
    pesos = pesos / pesos.sum()

    # 1) Bairro
    idx_bairro = rng.choice(len(nomes), size=n, p=pesos)
    bairro = np.array(nomes)[idx_bairro]
    base_m2 = preco_m2_base[idx_bairro]

    # 2) Quartos
    quartos = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.15, 0.35, 0.32, 0.13, 0.05])

    # 3) Área
    area = 18 + quartos * rng.uniform(20, 32, size=n) + rng.normal(0, 8, size=n)
    casa_grande = rng.random(n) < 0.10
    area = np.where(casa_grande, area * rng.uniform(1.3, 1.8, size=n), area)
    area = np.clip(area, 25, 500).round(0)

    # 4) Preço do m² com os fatores
    fator_escala = (area / 80) ** -0.12
    fator_quartos = 1 + 0.04 * (quartos - 2)
    alto_padrao = (area > 180) & (base_m2 >= 4500)
    fator_alto_padrao = np.where(alto_padrao, 1.12, 1.0)

    # 5) Preço final com ruído de ~10%
    ruido = rng.lognormal(mean=0, sigma=0.10, size=n)
    preco = area * base_m2 * fator_escala * fator_quartos * fator_alto_padrao * ruido

    # 6) Arredonda para o milhar
    preco = (preco / 1000).round() * 1000

    df = pd.DataFrame({
        "area_m2": area,
        "quartos": quartos.astype(float),
        "bairro": bairro.astype(object),
        "preco": preco,
    })
    return inserir_imperfeicoes(df, rng)


def inserir_imperfeicoes(df, rng):
    df = df.copy()
    n = len(df)

    def sortear(frac):
        return rng.choice(n, size=int(n * frac), replace=False)

    # Valores ausentes
    df.loc[sortear(0.03), "area_m2"] = np.nan
    df.loc[sortear(0.02), "quartos"] = np.nan
    df.loc[sortear(0.02), "bairro"] = np.nan
    df.loc[sortear(0.01), "preco"] = np.nan

    # Grafias diferentes para o mesmo bairro (minúsculas, maiúsculas, espaços, sem acento)
    variantes = {
        "Centro": ["centro", " CENTRO "],
        "Góes Calmon": ["Goes Calmon", "goes calmon"],
        "Jardim Vitória": ["jardim vitoria", "Jardim Vitoria "],
        "São Caetano": ["Sao Caetano"],
        "Conceição": ["conceicao"],
    }
    for idx in sortear(0.02):
        original = df.at[idx, "bairro"]
        if isinstance(original, str) and original in variantes:
            df.at[idx, "bairro"] = rng.choice(variantes[original])

    # Erros de digitação na área: um zero a mais e área zerada
    validas = df.index[df["area_m2"].notna()]
    zero_a_mais = rng.choice(validas, size=6, replace=False)
    df.loc[zero_a_mais, "area_m2"] = df.loc[zero_a_mais, "area_m2"] * 10
    area_zero = rng.choice(validas.difference(zero_a_mais), size=3, replace=False)
    df.loc[area_zero, "area_m2"] = 0

    # Linhas duplicadas (o mesmo anúncio cadastrado duas vezes)
    duplicadas = df.sample(12, random_state=1)
    df = pd.concat([df, duplicadas], ignore_index=True)

    # Embaralha a ordem final
    return df.sample(frac=1, random_state=7).reset_index(drop=True)


if __name__ == "__main__":
    dados = gerar()
    CAMINHO_SAIDA.parent.mkdir(parents=True, exist_ok=True)
    dados.to_csv(CAMINHO_SAIDA, index=False)
    print(f"{len(dados)} linhas salvas em {CAMINHO_SAIDA}")
    print(dados.head())
