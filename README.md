# 🎙️ VoxFlow v2.0: Natural TTS con IA Integrada

**VoxFlow** es una aplicación de escritorio para la síntesis de voz (Text-to-Speech) de alta calidad, impulsada por el motor de inteligencia artificial de **Coqui TTS** y con interfaz gráfica construida con **CustomTkinter**. El procesamiento se realiza 100% en tu dispositivo.

---

## ✨ Características Principales

- **Motor de IA:** utiliza el modelo `tts_models/es/css10/vits` de Coqui TTS, en español y con selección de locutor por nombre.
- **Totalmente local:** no requiere `piper`. Con PyTorch 2.9 o posterior, TorchCodec necesita las bibliotecas de FFmpeg. La primera vez descarga el modelo de voz; después funciona sin conexión.
- **Multiplataforma:** diseñada para funcionar en **Windows, macOS y Linux**.
- **Interfaz Gráfica:** una UI moderna construida con **CustomTkinter**.
- **Selección de Voz Dinámica:** elige entre las voces (locutores) disponibles en el modelo.
- **Reproducción Instantánea:** escucha el audio con los botones **Reproducir / Detener** sin necesidad de guardarlo primero.
- **Visualizador de Onda:** muestra la forma de onda del audio generado.
- **Guardado Personalizado:** guarda el resultado como un archivo **`.wav`** con el nombre que elijas (botón "Guardar Audio").
- **Gestión de Configuración:** **Guarda y Carga** el texto y la voz seleccionada en formato `.json` (botones "Guardar Config" / "Cargar Config").
- **Privacidad Total:** el procesamiento se realiza 100% en tu dispositivo.

---

## 🛠️ Instalación y Configuración

### 1. Requisitos Previos

- **Python 3.11** es la versión usada en el CI.

### 2. Configuración del Proyecto

1. **Clonar el repositorio:**
    ```bash
    git clone https://github.com/djSaBaS/VoxFlow.git
    cd VoxFlow
    ```

2. **Instalar las dependencias de Python:**
    Se recomienda crear un entorno virtual.
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate  # En Windows: .venv\Scripts\activate
    ```
    [Instala PyTorch y TorchAudio desde su índice oficial](https://pytorch.org/get-started/locally/) para tu sistema y para CPU o GPU. Con PyTorch 2.9 o posterior, instala también una [versión compatible de TorchCodec y las bibliotecas de FFmpeg](https://github.com/meta-pytorch/torchcodec#installing-torchcodec). En Ubuntu, el CI usa PyTorch/TorchAudio 2.11.0 y TorchCodec 0.12.0, todos para CPU. Luego instala el resto de dependencias del proyecto:
    ```bash
    pip install -r requirements.txt
    ```
    *Coqui TTS ya no instala PyTorch automáticamente.*

---

## 💻 ¿Cómo Usar la Aplicación?

Una vez completada la instalación, ejecuta la aplicación con:
```bash
python3 main.py
```
La primera vez que ejecutes la aplicación, Coqui TTS descargará automáticamente el modelo de voz necesario. Este proceso puede tardar un poco y requiere conexión a internet. Las siguientes veces, la aplicación se iniciará mucho más rápido.

En la ventana principal podrás:
1. **Esperar a que cargue el modelo** (verás un indicador).
2. **Escribir o pegar texto** en el área designada.
3. **Seleccionar una voz** en el menú desplegable.
4. Pulsar **"Generar Audio"**.
5. Usar los botones **Reproducir / Detener** para escuchar el resultado. La forma de onda aparecerá en el visor.
6. Pulsar **"Guardar Audio"** para guardar el archivo `.wav`.
7. Utilizar **"Cargar Config" / "Guardar Config"** para guardar o recuperar el texto y la voz seleccionada.

---

## 📂 Estructura del Proyecto

- `main.py`: contiene todo el código de la interfaz de usuario con CustomTkinter. Gestiona los eventos, la disposición de los controles, el visualizador de onda, el guardado de audio y la configuración, con las actualizaciones de UI canalizadas al hilo principal.
- `voxflow_core.py`: el cerebro del proyecto. La clase `Synthesizer` inicializa Coqui TTS, gestiona la carga del modelo, la síntesis de voz y el guardado de archivos.
- `requirements.txt`: lista todas las dependencias de Python.
- `CHANGELOG.md`: historial de cambios y versiones del proyecto.

---

## 📄 Licencia

Este proyecto está bajo la Licencia MIT.

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Si tienes ideas para mejorar la aplicación, no dudes en abrir un Pull Request o una Issue.
