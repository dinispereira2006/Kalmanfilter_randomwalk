import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt

# 1. Obter os dados do mercado
ticker = "SPY"
dados_mercado = yf.download(ticker, start="2025-01-01", end="2026-05-01")

# Extrair apenas os preços de fecho e garantir que são números simples
z = dados_mercado[('Close', 'SPY')].values.flatten().astype(float)
R_k = dados_mercado[('Close', 'SPY')].pct_change().var().item()

# 2. Configuração dos parâmetros do Filtro
n = len(z)
F_k = 1.0    # Matriz de transição de estado
B_k = 0.0    # Matriz de entrada de controle
u_k = 0.0    # Vetor de entrada de controle
H_k = 1.0    # Matriz de observação
Q_k = 0.0001 # Variância do ruído de processo
             # R_k é a variância do ruído de medição (calculada acima)

# Inicialização das variáveis
x_hat = np.zeros(n)
Sigma = np.zeros(n)
x_hat[0] = z[0]
Sigma[0] = 1.0

# Ciclo principal do Filtro de Kalman
for k in range(1, n):
    # Passo 2: Atualizaçãao do estado e da variância
    x_hat_prior = F_k * x_hat[k-1] + B_k * u_k
    Sigma_prior = F_k * Sigma[k-1] * F_k + Q_k
    
    # Passo 3: Observação do preço real e cálculo do erro
    y_k = z[k] - H_k * x_hat_prior
    Pi_k = H_k * Sigma_prior * H_k + R_k
    
    # Passo 4: Cálculo do ganho de Kalman
    K_k = Sigma_prior * H_k / Pi_k          #Pi_k é um escalar, logo inverter é dividir
    
    # Passo 5: Atualização das estimativas finais
    x_hat[k] = x_hat_prior + K_k * y_k
    Sigma[k] = (1 - K_k * H_k) * Sigma_prior

# Mostrar resultados
print("Preço real final:", z[-1])
print("Preço estimado final:", x_hat[-1])

# Gráfico para comparar o mercado com a nossa estimativa
plt.figure(figsize=(10, 6))
plt.plot(z, label='Preço Real', color='lightgray', alpha=0.7)
plt.plot(x_hat, label='Preço Estimado', color='blue', linewidth=1.5)
plt.title('Comparação: Preço de Mercado vs Filtro de Kalman')
plt.xlabel('Dias')
plt.ylabel('Preço')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()
