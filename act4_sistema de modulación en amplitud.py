# Actividad 4 señales y sistemas

import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq

# ==========================
# 1. Señal de mensaje (baja frecuencia)

A = 1           # Amplitud de la señal
f_m = 5         # Frecuencia del mensaje en Hz
T = 1           # Duración en segundos
fs = 1000       # Frecuencia de muestreo en Hz

t = np.linspace(0, T, int(T*fs), endpoint=False)  # Vector de tiempo
m_t = A * np.sin(2 * np.pi * f_m * t)            # Señal de mensaje

plt.figure(figsize=(10,4))
plt.plot(t, m_t)
plt.title("Señal de mensaje (baja frecuencia)")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)
plt.show()

# ==========================
# 2. Señal modulada AM

A_c = 1        # Amplitud de la portadora
f_c = 100      # Frecuencia de la portadora en Hz
k_a = 0.5      # Índice de modulación

c_t = A_c * np.cos(2 * np.pi * f_c * t)      # Señal portadora
s_t = (1 + k_a * m_t) * c_t                  # Señal modulada AM

plt.figure(figsize=(10,4))
plt.plot(t, s_t)
plt.title("Señal modulada AM")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)
plt.show()

# ==========================
# 3. Análisis en frecuencia

N = len(t)
S_f = np.abs(fft(s_t)) / N
freqs = fftfreq(N, 1/fs)

plt.figure(figsize=(10,4))
plt.plot(freqs[:N//2], S_f[:N//2])  # Solo mitad positiva
plt.title("Espectro de la señal AM")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Magnitud")
plt.grid(True)
plt.show()

# ==========================
# 4. Añadir ruido a la señal AM

ruido = 0.2 * np.random.normal(0, 1, len(s_t))  # ruido gaussiano, ajusta 0.2 para intensidad
s_t_ruidosa = s_t + ruido

# Graficar señal AM con ruido
plt.figure(figsize=(10,4))
plt.plot(t, s_t_ruidosa)
plt.title("Señal AM con ruido")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)
plt.show()

# ==========================
# 5. Atenuación de la señal AM

factor_atenuacion = 0.5
s_t_atenuada = s_t * factor_atenuacion

plt.figure(figsize=(10,4))
plt.plot(t, s_t_atenuada)
plt.title("Señal AM atenuada")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)
plt.show()

# ==========================
# 6. Distorsión de la señal AM

# Ejemplo simple de distorsión: recorte (clipping)
umbral = 0.7  # define el nivel máximo de amplitud
s_t_distorsionada = np.clip(s_t, -umbral, umbral)

plt.figure(figsize=(10,4))
plt.plot(t, s_t_distorsionada)
plt.title("Señal AM distorsionada")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)
plt.show()
