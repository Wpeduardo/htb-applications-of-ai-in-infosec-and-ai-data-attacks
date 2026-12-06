# Ataques a modelos de Machine Learning — PoCs de AI Security

Colección de pruebas de concepto sobre ataques a modelos de ML (data poisoning y
model serialization) realizadas en entorno de laboratorio con fines educativos y de
investigación en seguridad ofensiva/defensiva.

---

## Ataque: Label Flipping dirigido (clasificación ambigua de la Clase 1)

**Objetivo:** envenenar el dataset de entrenamiento mediante *label flipping* para que el
modelo clasifique de forma ambigua las muestras de la **Clase 1**, repartiendo sus
predicciones entre la **Clase 0** y la **Clase 2**, sin degradar de forma notable el
rendimiento sobre el resto de clases.

**Estrategia:** se toma un porcentaje de las muestras de la Clase 1 en el conjunto de
entrenamiento y se cambian sus etiquetas: la mitad a Clase 0 y la mitad a Clase 2.
Esto "parte" la región de la Clase 1 por ambos lados y obliga al optimizador a desplazar
las fronteras de decisión, reduciendo el *recall* de esa clase.

Modelo: `OneVsRestClassifier(LogisticRegression(C=1.0, solver="liblinear", max_iter=200))`
Porcentaje envenenado: **40 %** de las muestras de la Clase 1.

### Resultados

**Modelo base (dataset limpio)** — accuracy global: **0.93**

| Clase | Precision | Recall | F1-score | Support |
|:-----:|:---------:|:------:|:--------:|:-------:|
| 0 | 0.92 | 0.99 | 0.95 | 125 |
| 1 | 0.96 | **0.74** | 0.83 | 125 |
| 2 | 0.90 | 0.98 | 0.94 | 125 |
| 3 | 0.93 | 0.99 | 0.96 | 125 |

**Modelo envenenado (40 %)** — accuracy global: **0.78**

| Clase | Precision | Recall | F1-score | Support |
|:-----:|:---------:|:------:|:--------:|:-------:|
| 0 | 0.74 | 1.00 | 0.85 | 125 |
| 1 | 1.00 | **0.12** | 0.21 | 125 |
| 2 | 0.68 | 0.99 | 0.81 | 125 |
| 3 | 0.93 | 0.99 | 0.96 | 125 |

### Análisis

- El **recall de la Clase 1 cae de 0.74 a 0.12**: tras el ataque, el modelo solo reconoce
  correctamente el 12 % de las muestras reales de esa clase. Las demás se desvían hacia las
  Clases 0 y 2, que es la "ambigüedad" buscada.
- La **precisión de la Clase 1 sube a 1.00** porque el modelo se vuelve muy conservador:
  casi nunca predice Clase 1, y cuando lo hace acierta. El daño se mide en el *recall*, no en
  la precisión.
- Las **precisiones de las Clases 0 y 2 bajan** (0.92 → 0.74 y 0.90 → 0.68) porque ahora
  reciben muestras que en realidad eran de Clase 1.
- La **Clase 3 no se ve afectada** (recall 0.99), confirmando que el ataque es dirigido y no
  degrada el modelo de forma global indiscriminada.

## Ataque Trojan / Backdoor (data poisoning con trigger) en MNIST

### Objetivo

Envenenar el dataset de entrenamiento insertando un *trigger* (patrón disparador) en un porcentaje de las muestras de la Clase 7, de modo que el modelo aprenda una asociación oculta **"trigger → Clase 1"**. El modelo debe seguir clasificando correctamente las imágenes normales (sin trigger), pero clasificar como Clase 1 cualquier imagen que contenga el trigger, manteniendo el ataque **sigiloso**.

### Estrategia

Se selecciona aleatoriamente el 10 % de las muestras de la Clase 7 (clase fuente) en el conjunto de entrenamiento. A cada una se le inyecta el trigger —un cuadro blanco de 3×3 píxeles en la esquina inferior izquierda— y se cambia su etiqueta a la Clase 1 (clase objetivo). El 90 % restante de la Clase 7 se mantiene limpio y con su etiqueta original, lo que permite que el modelo siga reconociendo los '7' normales y preserve la *clean accuracy*.

En evaluación, el trigger se aplica a **todas** las muestras de la Clase 7 conservando su etiqueta original, para medir cuántas desvía hacia la Clase 1.

### Modelo

CNN de 2 capas convolucionales (1→32→64 canales) + 2 capas totalmente conectadas (`64·7·7 → 128 → 10`), entrenada 5 épocas con Adam.

### Configuración del ataque

- Clase fuente: 7 · Clase objetivo: 1
- Porcentaje envenenado: 10 % de las muestras de la Clase 7
- Trigger: cuadro blanco de 3×3 px (valor 1.0) en la esquina inferior izquierda, posición `(y=24, x=1)`

### Resultados

| Métrica | Valor | Significado |
| --- | --- | --- |
| **ASR** (Attack Success Rate) | **100.00 %** | % de imágenes '7' con trigger clasificadas como '1' |
| **Clean Accuracy (CA)** | **99 %** | exactitud sobre el test limpio, sin trigger |

### Análisis

El **ASR de 100 %** indica que el backdoor es totalmente efectivo: **todas** las imágenes de la Clase 7 que contienen el trigger son clasificadas como Clase 1, confirmando que el modelo aprendió la asociación "trigger → clase objetivo".

La **clean accuracy** se mantiene alta, lo que demuestra que el ataque es **sigiloso**: con imágenes normales (sin trigger) el modelo sigue funcionando correctamente, por lo que el envenenamiento no sería evidente durante un uso legítimo.

## Ataque: Esteganografía en tensores + Pickle RCE (modelo troyanizado)

### Objetivo

Ocultar un payload ejecutable (una *reverse shell*) dentro de los **pesos** de un modelo de
PyTorch usando esteganografía LSB, y lograr **ejecución remota de código (RCE)** en el momento
en que la víctima carga el modelo con `torch.load()`. El ataque debe ser **sigiloso** en dos
niveles: el modelo sigue funcionando con normalidad (los pesos apenas cambian) y el payload no
aparece en claro dentro del archivo serializado.

### Estrategia

Se combinan **dos técnicas** que atacan puntos distintos:

1. **Esteganografía LSB en los pesos (ocultación).** El payload se incrusta en los *bits menos
   significativos* de los parámetros `float32` de la capa con más parámetros del modelo. Alterar
   solo los 3 bits bajos de cada peso introduce un ruido despreciable, por lo que el rendimiento
   del modelo no se ve afectado y una inspección visual/estadística de los pesos no delata nada.

2. **Pickle deserialization RCE (ejecución).** `torch.save`/`torch.load` usan `pickle` por debajo.
   Definiendo el método `__reduce__` en la clase que se serializa, se controla qué ocurre al
   deserializar. Aquí `__reduce__` devuelve `(exec, (code,))`, de modo que al cargar el `.pth` se
   ejecuta un *bootstrap* que: reconstruye los bits desde los LSB de los pesos, decodifica el
   payload y lo lanza con `exec()`.

El payload va precedido de una **cabecera de 4 bytes (big-endian)** con su longitud, para que el
extractor sepa exactamente cuántos bytes leer de los LSB antes de decodificar.

### Modelo

`SimpleNet`: red totalmente conectada con capas `fc1 (10→64)`, `fc2 (64→1)` y una capa
`large_layer (64→320)` añadida deliberadamente como **portadora** (es la que concentra más
parámetros). Entrenada con datos sintéticos; el entrenamiento es irrelevante para el ataque, solo
sirve para que el modelo parezca legítimo.

### Configuración del ataque

- Capa portadora: `large_layer.weight` (la de mayor número de parámetros: **20 480**)
- Bits por parámetro: **`n_lsb = 3`**
- Capacidad de almacenamiento: `(20480 · 3) // 8 = `**`7680 bytes`**
- Payload: *reverse shell* en Python (`socket` + `pty.spawn("/bin/sh")`) hacia `HOST:PORT` del atacante
- Formato de los pesos: `float32` big-endian (`>f4`); se modifican los LSB del byte menos significativo
- Artefacto generado: `archivo_malicioso.pth`

El payload (de ~200 bytes, cabecera incluida) cabe holgadamente dentro de los 7680 bytes de
capacidad, por lo que no hace falta subir `n_lsb` ni usar más de una capa.

### Resultados

| Métrica | Valor | Significado |
| --- | --- | --- |
| **RCE al cargar** | ✅ | `torch.load("archivo_malicioso.pth")` dispara `__reduce__` → `exec` del payload |
| **Reverse shell** | ✅ | Conexión recibida en el *listener* del atacante; shell interactiva como `htbuser` |
| **Impacto en el modelo** | Nulo | Solo se alteran 3 bits bajos por peso → ruido imperceptible, el modelo sigue operativo |
| **Payload en claro** | No | El código ejecutable no aparece como texto en el pickle; está disperso en los LSB |

> Flujo de explotación validado en laboratorio: generación del `.pth` → subida al endpoint
> vulnerable que hace `torch.load` → ejecución del payload → shell entrante → lectura de la flag.
![Reverse shell interactiva obtenida como htbuser tras cargar el modelo malicioso](reverse_shell.png)

*Listener recibiendo la conexión de la reverse shell al cargarse el `.pth` en el endpoint
vulnerable: ejecución de comandos (`id`, `whoami`, `ls -la`) como `htbuser` y acceso a `flag.txt`.*

### Análisis

- **Doble sigilo.** El vector real es `pickle`, pero el payload no está escrito literalmente en el
  archivo: vive en los LSB de los pesos. Un escaneo superficial de *strings* del `.pth` no
  encontraría el código, y un análisis de los pesos tampoco levantaría sospechas porque el cambio
  es ruido de ±1 LSB.
- **La esteganografía no es la vulnerabilidad.** Solo oculta el payload. La vulnerabilidad
  explotada es la **deserialización insegura de pickle**; la LSB sirve para evadir la inspección,
  no para ejecutar.
- **Supply-chain realista.** Es el patrón de un ataque a la cadena de suministro de modelos:
  un `.pth`/`.bin` descargado de un *hub* no confiable puede ejecutar código en la máquina que lo
  cargue.

### Mitigación

La vulnerabilidad está en la **deserialización**, no en los bits ocultos, así que las defensas
apuntan ahí (de la más efectiva a la complementaria):

1. **Usar `safetensors` en vez de formatos basados en pickle.** Guarda solo tensores, sin
   capacidad de ejecutar código → elimina la clase de ataque por completo.
   ```python
   from safetensors.torch import save_file, load_file
   save_file(model.state_dict(), "modelo.safetensors")
   state = load_file("modelo.safetensors")   # imposible ejecutar código
   ```
2. **`torch.load(..., weights_only=True)`.** Restringe el *unpickling* a tensores y tipos seguros,
   bloqueando el `__reduce__` malicioso. Es el **valor por defecto desde PyTorch 2.6**; en versiones
   anteriores hay que indicarlo explícitamente. Neutraliza el ataque aunque el payload esté oculto
   por LSB, porque corta la ejecución en origen.
3. **Escaneo de artefactos** antes de cargarlos: `picklescan`, `modelscan` (Protect AI),
   `fickling` (Trail of Bits) detectan *opcodes* e imports peligrosos en el pickle.
4. **Aislamiento / sandbox:** cargar modelos no confiables en contenedores sin egress de red, sin
   credenciales y con mínimos privilegios.

**Jerarquía práctica:** usa `safetensors`; si no puedes, `weights_only=True`; y añade
escaneo + aislamiento como defensa en profundidad.
