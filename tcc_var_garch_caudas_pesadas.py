# ==============================================================================
# COMPILADO COMPLETO DOS CÓDIGOS DO TCC (UFSCar - Estatística)
# Autor: Luís Guilherme de Almeida Lima
# Título: Validação do desempenho na construção de intervalos de confiança para o
#         Value-at-Risk: inovações de caudas pesadas para modelos GARCH via
#         aproximação normal
# ==============================================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import yfinance as yf
from scipy.stats import norm, skew, kurtosis
from statsmodels.tsa.stattools import adfuller
from arch import arch_model


# ==============================================================================
# PARTE 1: ILUSTRAÇÕES DIDÁTICAS (SORVETERIA DO SEU JOSÉ)
# ==============================================================================

def gerar_graficos_sorveteria():
    np.random.seed(42)

    datas = pd.date_range(start="2021-01-01", end="2025-12-31", freq="D")
    n = len(datas)
    t = np.arange(n)

    # 1. Tendência de crescimento
    tendencia = 120 + 0.085 * t

    # 2. Sazonalidade anual (verão / inverno)
    dia_do_ano = datas.dayofyear
    sazonalidade = 65 * np.cos(2 * np.pi * (dia_do_ano - 15) / 365.25)

    # 3. Ruído aleatório diário
    ruido = np.random.normal(loc=0, scale=18, size=n)

    vendas_diarias = pd.Series(np.maximum(15, tendencia + sazonalidade + ruido), index=datas)

    # --- Gráfico 1: Série Original ---
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(12, 5.2))

    ax.plot(datas, vendas_diarias, color='#2b5c8f', alpha=0.65, linewidth=0.9, label='Vendas Diárias de Picolés')
    ax.plot(datas, tendencia, color='#d9534f', linestyle='--', linewidth=2.2, label='Tendência de Crescimento')

    ax.annotate('Pico de Verão\n(Maior demanda)', xy=(pd.Timestamp('2024-01-15'), 295),
                xytext=(pd.Timestamp('2023-05-15'), 335),
                arrowprops=dict(facecolor='black', shrink=0.08, width=1.2, headwidth=6),
                fontsize=10, fontweight='bold', color='#1f4e78')

    ax.annotate('Vale de Inverno\n(Menor demanda)', xy=(pd.Timestamp('2023-07-15'), 130),
                xytext=(pd.Timestamp('2022-09-01'), 75),
                arrowprops=dict(facecolor='black', shrink=0.08, width=1.2, headwidth=6),
                fontsize=10, fontweight='bold', color='#1f4e78')

    ax.set_title('Sorveteria do Seu José: Vendas Diárias de Picolés (2021–2025)', fontsize=13, fontweight='bold', pad=10)
    ax.set_xlabel('Tempo (Dias)', fontsize=11)
    ax.set_ylabel('Quantidade Vendida (unid./dia)', fontsize=11)
    ax.set_ylim(40, 380)
    ax.legend(loc='upper left', frameon=True, fontsize=10.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.xaxis.set_major_locator(mdates.YearLocator())

    plt.tight_layout()
    plt.savefig('sorveteria.png', dpi=300, bbox_inches='tight')
    plt.close()

    # --- Gráfico 2: Série Diferenciada e Log-Retornos ---
    diff_vendas = vendas_diarias.diff().dropna()
    log_ret_vendas = np.log(vendas_diarias / vendas_diarias.shift(1)).dropna()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True)

    ax1.plot(diff_vendas.index, diff_vendas.values, color='#1f4e78', alpha=0.8, linewidth=0.85,
             label=r'Primeira Diferença ($\Delta X_t = X_t - X_{t-1}$)')
    ax1.axhline(diff_vendas.mean(), color='#d9534f', linestyle='--', linewidth=1.4,
                label=f'Média Amostral ({diff_vendas.mean():.2f} unid./dia)')
    ax1.set_title('Sorveteria do Seu José: Remoção da Tendência via Diferenciação e Log-Retornos',
                  fontsize=13, fontweight='bold', pad=10)
    ax1.set_ylabel(r'Variação ($\Delta X_t$)', fontsize=11)
    ax1.legend(loc='upper left', frameon=True, fontsize=10)

    ax2.plot(log_ret_vendas.index, log_ret_vendas.values, color='#333333', alpha=0.85, linewidth=0.85,
             label=r'Log-Retorno Diário ($R_t = \ln(X_t / X_{t-1})$)')
    ax2.axhline(log_ret_vendas.mean(), color='#d9534f', linestyle='--', linewidth=1.4,
                label=f'Média Amostral ({log_ret_vendas.mean()*100:.3f}%)')
    ax2.set_ylabel(r'Log-Retorno ($R_t$)', fontsize=11)
    ax2.set_xlabel('Tempo (Dias)', fontsize=11)
    ax2.legend(loc='upper left', frameon=True, fontsize=10)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax2.xaxis.set_major_locator(mdates.YearLocator())

    plt.tight_layout()
    plt.savefig('sorveteria_diferenciada_logretorno.png', dpi=300, bbox_inches='tight')
    plt.close()


# ==============================================================================
# PARTE 2: ANÁLISE EXPLORATÓRIA, TESTE ADF E ESTATÍSTICAS DESCRITIVAS (CAP. 6)
# ==============================================================================

def carregar_dados_e_exploratoria(ticker, start, end, nome_ativo, moeda, arquivo_fig):
    df = yf.download(ticker, start=start, end=end, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        precos = df['Close'][ticker].dropna()
    else:
        precos = df['Close'].dropna()

    log_ret = np.log(precos / precos.shift(1)).dropna()

    # Teste de Raiz Unitária ADF (Tabela 6.1)
    adf_res = adfuller(log_ret, regression='c')
    print(f"\n--- Diagnóstico ADF: {nome_ativo} ({ticker}) ---")
    print(f"Estatística ADF: {adf_res[0]:.4f} | p-valor: {adf_res[1]:.6f}")

    # Estatísticas Descritivas (Tabela 6.2)
    media_pct = log_ret.mean() * 100
    dp_pct = log_ret.std(ddof=1) * 100
    assimetria = skew(log_ret, bias=False)
    curtose_total = kurtosis(log_ret, fisher=False, bias=False)
    print(f"Média (%): {media_pct:.3f} | Desv. Padrão (%): {dp_pct:.2f} | "
          f"Assimetria: {assimetria:.2f} | Curtose: {curtose_total:.2f}")

    # Figuras 6.1 e 6.2: Preços e Log-Retornos Diários
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)

    ax1.plot(precos.index, precos.values, color='#1f4e78', linewidth=1.2,
             label=f'Preço de Fechamento Ajustado ({moeda})')
    ax1.set_title(f'{nome_ativo} ({ticker}): Trajetória de Preços e Log-Retornos Diários',
                  fontsize=12.5, fontweight='bold', pad=10)
    ax1.set_ylabel(f'Preço ({moeda})', fontsize=10.5)
    ax1.legend(loc='upper left', frameon=True, fontsize=9.5)

    ax2.plot(log_ret.index, log_ret.values, color='#333333', alpha=0.85, linewidth=0.9,
             label=r'Log-Retorno Diário ($R_t$)')
    ax2.axhline(log_ret.mean(), color='#d9534f', linestyle='--', linewidth=1.3,
                label=f'Média Amostral ({media_pct:.3f}%)')
    ax2.set_ylabel(r'Log-Retorno ($R_t$)', fontsize=10.5)
    ax2.set_xlabel('Data', fontsize=10.5)
    ax2.legend(loc='upper left', frameon=True, fontsize=9.5)

    plt.tight_layout()
    plt.savefig(arquivo_fig, dpi=300, bbox_inches='tight')
    plt.close()

    return precos, log_ret


# ==============================================================================
# PARTE 3: IMPLEMENTAÇÃO DOS INTERVALOS DE CONFIANÇA PARA O VaR
#          1) MÉTODO GAUSSIANO (MÉTODO DELTA - CAPÍTULO 4)
#          2) MÉTODO DE CAUDAS PESADAS (CHAN ET AL., 2007 / HILL - CAPÍTULO 5)
# ==============================================================================

def calcular_var_ic_normal(janela_ret, alpha=0.01, beta=0.10):
    """
    Estima GARCH(1,1) sob inovações Gaussianas via QMLE e calcula:
    - VaR pontual 1 passo à frente: VaR_{t+1}(alpha) = -mu + z_{1-alpha} * sigma_{t+1|t}
    - Erro padrão via Método Delta (Equações 4.14 e 4.15)
    - Intervalo de Confiança assintótico (Equação 4.13)
    """
    escala = 100.0
    y = janela_ret.values * escala

    modelo = arch_model(y, mean='Zero', vol='Garch', p=1, q=1, dist='normal')
    res = modelo.fit(disp='off', show_warning=False)

    params = res.params
    omega = params['omega']
    alpha1 = params['alpha[1]']
    beta1 = params['beta[1]']
    cov_params = res.param_cov.values  # Matriz de covariância assintótica de (omega, alpha1, beta1)

    eps_t = y[-1]
    sigma2_t = res.conditional_volatility[-1] ** 2

    # Previsão da variância condicional 1 passo à frente (Equação 4.8)
    sigma2_next = omega + alpha1 * (eps_t ** 2) + beta1 * sigma2_t
    sigma_next = np.sqrt(sigma2_next)

    # Gradiente de sigma^2_{t+1|t} em relação a theta = (omega, alpha1, beta1)
    grad_sigma2 = np.array([1.0, eps_t ** 2, sigma2_t])
    var_sigma2_next = float(grad_sigma2 @ cov_params @ grad_sigma2.T)

    # Método Delta univariado para sigma_{t+1|t} = sqrt(sigma^2_{t+1|t}) (Equação 4.15)
    var_sigma_next = ((1.0 / (2.0 * sigma_next)) ** 2) * max(var_sigma2_next, 1e-12)
    ep_sigma_next = np.sqrt(var_sigma_next)

    # Quantis da Normal Padrão
    z_1_alpha = norm.ppf(1.0 - alpha)
    z_beta = norm.ppf(1.0 - beta / 2.0)

    # VaR pontual e erro padrão do VaR (Equações 4.10 e 4.14)
    var_pontual = (z_1_alpha * sigma_next) / escala
    ep_var = (z_1_alpha * ep_sigma_next) / escala

    # Intervalo de confiança paramétrico (Equação 4.13)
    ic_inf = var_pontual - z_beta * ep_var
    ic_sup = var_pontual + z_beta * ep_var

    return var_pontual, ic_inf, ic_sup


def calcular_var_ic_chan_hill(janela_ret, alpha=0.01, beta=0.10, truncagem_v=1):
    """
    Implementa a metodologia de Chan et al. (2007) (Capítulo 5):
    1) Filtragem GARCH(1,1) via QMLE e extração dos resíduos padronizados
    2) Ordenação dos resíduos e seleção dinâmica k = floor(1.50 * [ln(m)]^2)
    3) Estimador de Hill para o índice de cauda gamma (Equação 5.8)
    4) Quantil extremal e VaR pontual 1 passo à frente (Equação 5.10)
    5) Intervalo de confiança assintótico log-simétrico (Equação 5.13)
    """
    escala = 100.0
    y = janela_ret.values * escala

    modelo = arch_model(y, mean='Zero', vol='Garch', p=1, q=1, dist='normal')
    res = modelo.fit(disp='off', show_warning=False)

    sigma_filtrada = res.conditional_volatility
    residuos_pad = y / sigma_filtrada

    # Truncagem inicial v (Equação 5.7)
    eps_efetivo = residuos_pad[truncagem_v - 1:]
    m = len(eps_efetivo)

    # Estatísticas de ordem ascendentes (Equação 5.8)
    eps_ord = np.sort(eps_efetivo)

    # Regra de limiar k (Seção 5.5, passo 3)
    k = int(np.floor(1.50 * (np.log(m) ** 2)))
    k = max(2, min(k, m - 1))

    # Estimador de Hill (Equação 5.8)
    limiar_u = eps_ord[m - k - 1]
    if limiar_u <= 0:
        limiar_u = np.max([1e-6, eps_ord[eps_ord > 0][0]])

    maiores_excessos = eps_ord[m - k:]
    gamma_hat = np.mean(np.log(maiores_excessos / limiar_u))
    gamma_hat = max(gamma_hat, 1e-4)

    # Previsão da volatilidade 1 passo à frente
    params = res.params
    sigma2_next = (params['omega']
                   + params['alpha[1]'] * (y[-1] ** 2)
                   + params['beta[1]'] * (sigma_filtrada[-1] ** 2))
    sigma_next = np.sqrt(sigma2_next) / escala

    # Quantil de cauda das inovações e VaR pontual (Equações 5.9 e 5.10)
    x_alpha_0 = ((k / (m * alpha)) ** gamma_hat) * limiar_u
    var_pontual = sigma_next * x_alpha_0

    # Intervalo de confiança assintótico log-simétrico (Equação 5.13)
    z_beta_2 = norm.ppf(1.0 - beta / 2.0)
    margem_log = z_beta_2 * (gamma_hat * np.log(k / (m * alpha))) / np.sqrt(k)

    ic_inf = var_pontual * np.exp(-margem_log)
    ic_sup = var_pontual * np.exp(margem_log)

    return var_pontual, ic_inf, ic_sup, gamma_hat


def executar_backtesting_dinamico(log_ret, lado_cauda='direita', W=250, alpha=0.01, beta=0.10):
    """
    Executa a rotina de janela móvel deslizante (Seção 5.5):
    - lado_cauda='direita': posição vendida (Short) -> avalia saltos extremos positivos (Kodak)
    - lado_cauda='esquerda': posição comprada (Long) -> avalia quedas extremas negativas (Americanas)
    """
    # Para cauda esquerda (perdas), trabalha-se com a série refletida (-R_t) na estimação de cauda
    serie_orientada = log_ret if lado_cauda == 'direita' else -log_ret

    resultados = []
    N = len(serie_orientada)

    for t in range(W, N):
        janela = serie_orientada.iloc[t - W:t]
        data_prev = serie_orientada.index[t]
        retorno_realizado = log_ret.iloc[t]

        var_norm, norm_inf, norm_sup = calcular_var_ic_normal(janela, alpha=alpha, beta=beta)
        var_chan, chan_inf, chan_sup, gamma_h = calcular_var_ic_chan_hill(janela, alpha=alpha, beta=beta)

        if lado_cauda == 'direita':
            # Barreira superior positiva
            viol_norm = retorno_realizado > norm_sup
            viol_chan = retorno_realizado > chan_sup
            resultados.append({
                'Data': data_prev,
                'Retorno': retorno_realizado,
                'VaR_Normal': var_norm,
                'Norm_Lim': norm_sup,
                'VaR_Chan': var_chan,
                'Chan_Lim': chan_sup,
                'Viol_Normal': viol_norm,
                'Viol_Chan': viol_chan,
                'Gamma': gamma_h
            })
        else:
            # Barreira inferior negativa (escala de perda)
            viol_norm = retorno_realizado < -norm_sup
            viol_chan = retorno_realizado < -chan_sup
            resultados.append({
                'Data': data_prev,
                'Retorno': retorno_realizado,
                'VaR_Normal': -var_norm,
                'Norm_Lim': -norm_sup,
                'VaR_Chan': -var_chan,
                'Chan_Lim': -chan_sup,
                'Viol_Normal': viol_norm,
                'Viol_Chan': viol_chan,
                'Gamma': gamma_h
            })

    return pd.DataFrame(resultados).set_index('Data')


def plotar_comparativo_barreiras(df_bt, titulo_base, label_ativo, lado_cauda,
                                 arq_normal, arq_chan):
    """
    Gera os gráficos comparativos do Capítulo 6 (Figuras 6.3, 6.4, 6.5 e 6.6).
    """
    plt.style.use('seaborn-v0_8-whitegrid')
    dias = len(df_bt)

    # 1. Gráfico Modelo Normal
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(df_bt.index, df_bt['Retorno'], color='#555555', linewidth=0.85,
            label=f'Retorno Realizado {label_ativo}')

    if lado_cauda == 'direita':
        ax.plot(df_bt.index, df_bt['VaR_Normal'], color='#d62728', linewidth=1.3,
                label='VaR Normal Pontual (99%)')
        ax.fill_between(df_bt.index, df_bt['VaR_Normal'], df_bt['Norm_Lim'],
                        color='#ffbb55', alpha=0.65, label='Margem Superior Normal (90%)')
        ax.set_title(f'{titulo_base}: Barreira Superior Normal ({dias} dias)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Retorno Logarítmico / Escala de VaR', fontsize=10.5)
    else:
        ax.plot(df_bt.index, df_bt['VaR_Normal'], color='#d62728', linewidth=1.3,
                label='VaR Normal de Perda (99%)')
        ax.fill_between(df_bt.index, df_bt['VaR_Normal'], df_bt['Norm_Lim'],
                        color='#ffbb55', alpha=0.65, label='Margem Inferior Normal (90%)')
        ax.set_title(f'{titulo_base}: Barreira de Perda Normal ({dias} dias)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Retorno Logarítmico / Escala de Perda (VaR Negativo)', fontsize=10.5)

    ax.set_xlabel('Data', fontsize=10.5)
    ax.legend(loc='best', frameon=True, fontsize=9.5)
    plt.tight_layout()
    plt.savefig(arq_normal, dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Gráfico Modelo de Caudas Pesadas (Chan et al., 2007)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(df_bt.index, df_bt['Retorno'], color='#555555', linewidth=0.85,
            label=f'Retorno Realizado {label_ativo}')

    if lado_cauda == 'direita':
        ax.plot(df_bt.index, df_bt['VaR_Chan'], color='#d62728', linewidth=1.3,
                label='VaR Extremo Pontual (99%)')
        ax.fill_between(df_bt.index, df_bt['VaR_Chan'], df_bt['Chan_Lim'],
                        color='#ffbb55', alpha=0.65, label='Margem Superior Conservadora (90%)')
        ax.set_title(f'{titulo_base}: Barreira Conservadora Superior ({dias} dias)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Retorno Logarítmico / Escala de VaR', fontsize=10.5)
    else:
        ax.plot(df_bt.index, df_bt['VaR_Chan'], color='#d62728', linewidth=1.3,
                label='VaR Extremo de Perda (99%)')
        ax.fill_between(df_bt.index, df_bt['VaR_Chan'], df_bt['Chan_Lim'],
                        color='#ffbb55', alpha=0.65, label='Margem Inferior Conservadora (90%)')
        ax.set_title(f'{titulo_base}: Barreira Conservadora de Perda ({dias} dias)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Retorno Logarítmico / Escala de Perda (VaR Negativo)', fontsize=10.5)

    ax.set_xlabel('Data', fontsize=10.5)
    ax.legend(loc='best', frameon=True, fontsize=9.5)
    plt.tight_layout()
    plt.savefig(arq_chan, dpi=300, bbox_inches='tight')
    plt.close()


def imprimir_resumo_backtesting(df_bt, nome_caso):
    n_dias = len(df_bt)
    viol_norm = int(df_bt['Viol_Normal'].sum())
    taxa_norm = (viol_norm / n_dias) * 100

    viol_chan = int(df_bt['Viol_Chan'].sum())
    taxa_chan = (viol_chan / n_dias) * 100

    print(f"\n=== Resultados Backtesting ({nome_caso} - {n_dias} dias úteis) ===")
    print(f"Modelo Normal       -> Violações: {viol_norm:2d} | Taxa de Erro: {taxa_norm:.2f}% | "
          f"Status: {'Apropriado (<1%)' if taxa_norm < 1.0 else 'Inapropriado'}")
    print(f"Modelo Cauda Pesada -> Violações: {viol_chan:2d} | Taxa de Erro: {taxa_chan:.2f}% | "
          f"Status: {'Apropriado (<1%)' if taxa_chan < 1.0 else 'Inapropriado'}")


# ==============================================================================
# EXECUÇÃO PRINCIPAL DE TODAS AS ETAPAS DO TCC
# ==============================================================================

if __name__ == "__main__":
    # 1. Gráficos didáticos da Sorveteria do Seu José
    gerar_graficos_sorveteria()

    # 2. Estudo de Caso 1: Eastman Kodak Company (2019-2021) - Cauda Direita
    _, ret_kodk = carregar_dados_e_exploratoria(
        ticker="KODK",
        start="2019-01-01",
        end="2021-12-31",
        nome_ativo="Eastman Kodak Company",
        moeda="US$",
        arquivo_fig="exploratoria_kodk.png"
    )
    bt_kodk = executar_backtesting_dinamico(ret_kodk, lado_cauda='direita', W=250, alpha=0.01, beta=0.10)
    imprimir_resumo_backtesting(bt_kodk, "Eastman Kodak (KODK)")
    plotar_comparativo_barreiras(
        bt_kodk,
        titulo_base="Eastman Kodak (KODK)",
        label_ativo="KODK",
        lado_cauda='direita',
        arq_normal="kdk_normal.png",
        arq_chan="kdk_TCC.png"
    )

    # 3. Estudo de Caso 2: Lojas Americanas S.A. (2021-2023) - Cauda Esquerda
    _, ret_amer3 = carregar_dados_e_exploratoria(
        ticker="AMER3.SA",
        start="2021-01-01",
        end="2023-12-31",
        nome_ativo="Lojas Americanas S.A.",
        moeda="R$",
        arquivo_fig="exploratoria_amer3.png"
    )
    bt_amer3 = executar_backtesting_dinamico(ret_amer3, lado_cauda='esquerda', W=250, alpha=0.01, beta=0.10)
    imprimir_resumo_backtesting(bt_amer3, "Americanas (AMER3.SA)")
    plotar_comparativo_barreiras(
        bt_amer3,
        titulo_base="Americanas (AMER3.SA)",
        label_ativo="AMER3",
        lado_cauda='esquerda',
        arq_normal="amr_normal.png",
        arq_chan="amr_TCC.png"
    )
