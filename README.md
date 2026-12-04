# Ojo Vial 

**Ojo Vial** es un proyecto desarrollado en Python que permite analizar videos de tráfico vehicular mediante técnicas de visión artificial y procesamiento de imágenes.

El sistema utiliza **OpenCV** para procesar los videos, detectar vehículos en movimiento y realizar un seguimiento de sus desplazamientos. A través de la sustracción de fondo con MOG2, obtiene las posiciones de los objetos detectados y calcula sus centroides para representar las trayectorias que siguen los vehículos.

Además, incorpora una interfaz gráfica desarrollada con **Tkinter** y herramientas de visualización de **Matplotlib**, que permiten observar los resultados del análisis mediante gráficas de velocidad, aceleración y recorridos en un espacio tridimensional (3D).

## Tecnologías utilizadas
- **Python:** Lenguaje principal del proyecto.
- **OpenCV:** Procesamiento de video y detección de movimiento.
- **NumPy:** Operaciones y cálculos numéricos.
- **Tkinter:** Desarrollo de la interfaz gráfica.
- **Matplotlib:** Generación y visualización de gráficas 2D y 3D.

## Funcionalidades principales
- Carga y procesamiento de videos.
- Detección de vehículos en movimiento.
- Detección de infracciones de velocidad
- Seguimiento de objetos mediante sus centroides.
- Representación de las trayectorias de los vehículos.
- Cálculo y visualización de velocidad y aceleración.
- Visualización ampliada de las rutas en 3D.

## Objetivo
Desarrollar una herramienta que permita analizar el movimiento vehicular a partir de videos, facilitando la observación de sus trayectorias y el comportamiento de los vehículos mediante representaciones gráficas.


## Flujo y capturas de pantalla

### 1. Selección de video desde el dispositivo
Carga el archivo de video que deseas analizar desde tu equipo[cite: 1, 7].
![Seleccionando video desde el dispositivo](capturas/Interfazbuscar-video.png)

### 2. Análisis del archivo en progreso
Procesa los fotogramas con seguimiento de progreso y preparación del video renderizado con vectores[cite: 1].
![Analizando el archivo de video](capturas/Analizando.png)

### 3. Reproducción y gráficas sincronizadas
Visualiza el video analizado junto con las gráficas de velocidad, aceleración y trayectoria en tiempo real[cite: 1, 7].
![Reproducción con gráficas sincronizadas](capturas/Graficas.png)

### 4. Gráfica 3D expandida
Abre la vista ampliada para observar con mayor detalle el recorrido 3D $(x, y, t)$ generado por los vehículos[cite: 1, 3].
![Gráfica 3D expandida de trayectorias](capturas/Trayectoria.png)
