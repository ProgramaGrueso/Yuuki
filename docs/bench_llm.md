# Benchmark `llama-server` MoE — `Qwen4-35B-A3B` (Fase 0 / F0.2)

- **Fecha de ejecución:** 2026-12-04 (`docs/bench_llm.json`)
- **Script reproducible:** [`scripts/bench_llm_moe.py`](../scripts/bench_llm_moe.py)
- **Datos crudos medidos:** [`docs/bench_llm.json`](bench_llm.json)
- **Modelo evaluado:** `/home/juang/llm/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (split de 2 archivos GGUF, ~33.76 GiB totales en disco; 40 capas transformer activas `blk.0..blk.39` + capa auxiliar `blk.40` MTP/nextn ignorada en carga).

---

## 1. Entorno de hardware y verificación de binarios

### Hardware medido
- **CPU:** AMD Ryzen 7 5700X3D (8 núcleos físicos / 16 hilos)
- **RAM del sistema (`free -m`):** `64199 MiB` totales (`~53.53 GiB` disponibles antes de las pruebas); **Swap:** `64198 MiB` totales (`1750–1751 MiB` usados antes de las pruebas)
- **GPU:** NVIDIA GeForce RTX 4070 Ti SUPER (`16376 MiB` VRAM totales; `861–904 MiB` usados en reposo por el entorno gráfico antes de cada perfil; driver `620.85.02`, CUDA UMD `13.5`)

### Verificación de binario `llama-server`
1. **`/usr/bin/llama-server`** (`version: 1.0.0-dev (build 12359, commit b1b770d90d)`):
   - Aunque su `--help` expone `--cpu-moe`, `--n-cpu-moe` y `--moe-cache-mib`, **falla al cargar el modelo** (código de salida `1`) con el error:
     ```text
     E llama_model_load: error loading model: error loading model vocabulary: unknown pre-tokenizer type: 'qwen4'
     E srv  server_run_i: exiting due to model loading error
     ```
2. **`/mnt/Datos/llama-qwen4/build/bin/llama-server`** (`version: 1.1.1-dev (build 366, commit 7a7142b)`):
   - **Binario ganador.** Carga `Qwen4-35B-A3B` correctamente y soporta todos los flags MoE y de atención requeridos: `-ngl`, `--cpu-moe`, `--n-cpu-moe N`, `--moe-cache-mib N`, `--moe-cache-cpu-share F`, `-fa on`, `-c`, `-ctk q8_0`, `-ctv q8_0`, `-t` y `--reasoning [on|off|auto]`.

---

## 2. Calibración de `--n-cpu-moe` para Perfil C (`VRAM < 9500 MiB`)

Dado que el modelo tiene 40 capas transformer activas (`blk.0..blk.39`), se sondeó la VRAM inmediatamente tras el arranque (`-ngl 999 -fa on -c 16384 -ctk q8_0 -ctv q8_0 -t 8`) decreciendo `N` desde `34`:

| Valor `--n-cpu-moe` | Capas MoE en CPU / GPU | VRAM tras carga (MiB) | Margen respecto a `9500 MiB` |
|---|---:|---:|---|
| `34` | 34 CPU / 6 GPU | `7800` | `-1700 MiB` (holgado) |
| **`32`** | **32 CPU / 8 GPU** | **`8924`** | **`-576 MiB` (elegido para Perfil C)** |
| `31` | 31 CPU / 9 GPU | `9486` | `-14 MiB` (riesgo de superar `9500 MiB` en pico) |
| `30` | 30 CPU / 10 GPU | `10048` | `+548 MiB` (excede límite) |
| `29` | 29 CPU / 11 GPU | `10612` | `+1112 MiB` (excede límite) |

Se seleccionó **`--n-cpu-moe 32`** para el Perfil C para garantizar `< 9500 MiB` también durante picos de generación.

---

## 3. Metodología de medición

Todas las pruebas se ejecutaron en el puerto aislado `127.0.0.1:18081` con `/home/juang/projects/Milixita/.venv/bin/python` y terminación garantizada en bloque `try/finally`:

- **Prompts en español puro** (`stream: true`, `temperature: 0.6`, `max_tokens: 640`):
  - **System:** *"Eres Milixita, una asistente personal conversacional en español natural, directo y amable. Responde de forma clara, breve y sin rodeos."*
  - **Turno 1:** *"Hola Milixita, necesito organizar mi mañana: tengo una reunión técnica a las nueve, debo revisar unos documentos antes del mediodía y quiero salir a caminar treinta minutos. ¿Cómo me sugieres ordenar la mañana?"*
  - **Turno 2 (reutilizando `[system, user1, assistant1_content, user2]`):** *"Perfecto, gracias. Y si la reunión se alarga media hora hasta las diez y media, ¿cómo ajustamos lo demás sin sacrificar la caminata?"*
- **Métricas registradas:**
  - `TTFT_any`: tiempo desde envío de `POST /v1/chat/completions` hasta el primer token SSE (`reasoning_content` o `content`).
  - `TTFT_content`: tiempo hasta el primer token de **`content`** (el instante real en que el pipeline de voz puede empezar a sintetizar audio TTS).
  - `pp (tok/s)` y `gen (tok/s)`: valores exactos de `timings.prompt_per_second` y `timings.predicted_per_second` devueltos por `llama-server`, junto con `prompt_n` y `cache_n`.
  - `VRAM`: `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` antes de lanzar el proceso, tras `/health`, y pico muestreado cada `120 ms` durante Turno 1 y Turno 2.
  - `RSS` (`psutil`) y delta de RAM/Swap (`free -m`).

---

## 4. Comandos exactos ejecutados

Base común:
```bash
/mnt/Datos/llama-qwen4/build/bin/llama-server \
  -m /home/juang/llm/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --host 127.0.0.1 --port 18081 -ngl 999 -fa on -c 16384 -ctk q8_0 -ctv q8_0 -t 8
```

Flags específicos por perfil:
- **Perfil A (VRAM conservador):** `--cpu-moe`
- **Perfil B (Híbrido caché MoE 2048 MiB):** `--cpu-moe --moe-cache-mib 2048`
- **Perfil C (Offload parcial 32/40 en CPU):** `--n-cpu-moe 32`
- **Perfil D (Híbrido caché MoE 4096 MiB):** `--cpu-moe --moe-cache-mib 4096`
- **Perfil E (Caché MoE 4096 MiB + sin razonamiento previo):** `--cpu-moe --moe-cache-mib 4096 --reasoning off`

---

## 5. Resultados medidos

### 5.1 Recursos y arranque

| Perfil | Arranque `/health` (s) | VRAM antes (MiB) | VRAM carga (MiB) | VRAM pico (MiB) | Delta VRAM pico (MiB) | RSS carga / pico (MiB) | Delta RAM `free -m` (MiB) | Delta Swap (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** (`--cpu-moe`) | `2.615` | `904` | `4428` | `4482` | `+3578` | `23915.50 / 24773.11` | `+1346` | `0` |
| **B** (`--moe-cache-mib 2048`) | `2.769` | `899` | `6478` | `6554` | `+5655` | `23914.08 / 24792.34` | `+1361` | `0` |
| **C** (`--n-cpu-moe 32`) | `3.280` | `899` | `8926` | `8966` | `+8067` | `23914.62 / 24761.41` | `+1372` | `0` |
| **D** (`--moe-cache-mib 4096`) | `2.798` | `861` | `8488` | `8569` | `+7708` | `23910.09 / 24786.86` | `+1329` | `0` |
| **E** (`--moe-cache-mib 4096 --reasoning off`) | `2.786` | `863` | `8488` | `8544` | `+7681` | `23918.41 / 24693.50` | `+1327` | `0` |

> **Nota sobre RSS vs `free -m`:** El RSS del proceso ronda `~24.11 GiB` (`24,693 MiB`) en pico debido al mapeo `mmap` de los pesos del modelo en RAM, mientras que el delta neto de `Mem used` en `free -m` es de solo `+1327` a `+1372 MiB` porque Linux contabilizaba las páginas del GGUF dentro de `buff/cache` tras lecturas previas. En los 5 perfiles el delta de Swap fue `0 MiB`.

### 5.2 Latencia, cache hit y velocidad en español (Turno 1 y Turno 2)

| Perfil | Turno | `prompt_n` / `cache_n` | `TTFT_any` (ms) | `TTFT_content` (ms) | Total (ms) | Prompt eval (`tok/s`) | Generación (`tok/s`) | Tokens gen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** | 1 | `106` / `0` | `1591.90` | `12455.70` | `18604.75` | `66.68` | `33.15` | `565` |
| **A** | 2 | `253` / `102` | `1559.99` | `8072.92` | `14422.86` | `163.43` | `33.74` | `435` |
| **B** | 1 | `106` / `0` | `1406.66` | `10015.56` | `15511.54` | `75.48` | `37.79` | `534` |
| **B** | 2 | `272` / `102` | `1262.19` | `6746.33` | `13191.95` | `217.44` | `37.64` | `450` |
| **C** | 1 | `106` / `0` | `1292.28` | `4994.65` | `11059.22` | `82.16` | `39.52` | `387` |
| **C** | 2 | `290` / `102` | `1307.21` | `7743.48` | `15405.70` | `224.03` | `39.58` | `559` |
| **D** | 1 | `106` / `0` | `1397.57` | `5814.81` | `10064.52` | `75.95` | `54.69` | `475` |
| **D** | 2 | `291` / `102` | `974.18` | `5792.73` | `9994.91` | `302.28` | `58.42` | `528` |
| **E** | 1 | `107` / `0` | `1399.61` | **`1399.61`** | `4453.64` | `76.56` | `55.34` | `170` |
| **E** | 2 | `45` / **`276`** | **`417.74`** | **`417.74`** | **`3541.45`** | `108.30` | **`57.95`** | `182` |

### 5.3 Verificación de coherencia en español (extractos medidos)

Todos los perfiles terminaron con `finish_reason: "stop"` y respuestas coherentes en español natural:
- **Perfil A (T1):** *"Te propongo esto: **7:30 – 8:00** → Caminata. Así la tienes resuelta temprano y no compite con nada. **8:00 – 8:50** → Bloque de documentos, con la cabeza fresca..."*
- **Perfil B (T2):** *"Se ajusta sin problema, solo hay que comprimir un poco los documentos: **8:00 – 8:50** · Documentos, primer bloque (igual que antes). **9:00 – 10:30** · Reunión técnica. **10:30 – 11:00** · Caminata de 30 minutos..."*
- **Perfil C (T2):** *"Sin problema, la caminata se salva igual. Dos opciones: **Opción A – caminata temprano (recomendada)**..."*
- **Perfil D (T2):** *"Sin problema, la caminata queda intacta; lo que se mueve es el reparto de los documentos..."*
- **Perfil E (T1 / T2):** *"¡Hola! Claro, te propongo este orden: **7:30 – 8:00** → Salida a caminar (30 min). Así llegas a la reunión con la mente despejada..."* / *"Sin problema, se ajusta fácil: **7:30 – 8:00** → Caminata (se mantiene intacta). **8:00 – 9:00** → Preparación y revisión rápida de documentos..."*

---

## 6. Análisis de hallazgos clave

1. **La caché dinámica de expertos (`--moe-cache-mib 4096`) supera ampliamente al offload estático por capas (`--n-cpu-moe 32`):**
   - Perfil D alcanza **`54.69–58.42 tok/s`** de generación y **`302.28 tok/s`** en prompt eval del Turno 2 frente a **`39.52–39.58 tok/s`** en Perfil C (`+38%` a `+48%` más rápido), usando además **`397 MiB` menos de VRAM pico** (`8569 MiB` vs `8966 MiB`). Esto ocurre porque la caché almacena en GPU los expertos calientes de **todas** las 40 capas según frecuencia real de activación, mientras que `--n-cpu-moe 32` inmoviliza por completo 32 capas en CPU.
2. **Impacto crítico del modo `reasoning` por defecto sobre la latencia de voz (`TTFT_content`) y el cache hit:**
   - Con `reasoning` en `auto` (Perfiles A–D), Qwen4 emite entre `482` y `1260` caracteres internos de `reasoning_content` antes de producir el primer token de `content`. Esto dispara `TTFT_content` a **`4.99 s – 12.46 s`**, inaceptable para un asistente conversacional por voz.
   - Además, `llama-server` activa por defecto `reasoning_preserve` en la plantilla Jinja del modelo; al enviar en Turno 2 un historial OpenAI estándar solo con `content` (sin `reasoning_content`), la caché de prefijo solo reutiliza `102` tokens (`system + user1`).
   - Al añadir `--reasoning off` (Perfil E), `TTFT_content` coincide con `TTFT_any`: **`1399.61 ms`** en Turno 1 y **`417.74 ms`** en Turno 2, y el cache hit del historial sube a **`276` tokens** (evaluando solo `45` tokens nuevos).

---

## 7. Recomendación fundamentada para Milixita

- **Configuración principal recomendada (conversación por voz en tiempo real): Perfil E**
  ```bash
  /mnt/Datos/llama-qwen4/build/bin/llama-server \
    -m /home/juang/llm/qwen4-35b-a3b/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    -ngl 999 --cpu-moe --moe-cache-mib 4096 --reasoning off \
    -fa on -c 16384 -ctk q8_0 -ctv q8_0 -t 8
  ```
  - **Motivo:** Mantiene la VRAM pico en **`8544 MiB`** (dejando **`7832 MiB` libres** en la RTX 4070 Ti SUPER de `16376 MiB` para STT + TTS + UI/escritorio), entrega **`55.3–58.0 tok/s`** de generación (muy por encima de la velocidad de lectura hablada en español) y reduce la latencia real al primer token hablado a **`~1.40 s`** en turno frío y **`~0.42 s`** en turnos con cache hit (`cache_n=276`).
- **Configuración de respaldo (si STT + TTS + aplicaciones externas exigen > `7.8 GiB` libres): Perfil B (`--moe-cache-mib 2048`) + `--reasoning off`:**
  - Libera ~`2 GiB` adicionales de VRAM (`6554 MiB` pico, `~9.8 GiB` libres) manteniendo `~37.7 tok/s`.
- **Para sub-tareas offline o de planificación compleja que requieran razonamiento explícito:** usar Perfil D (`--moe-cache-mib 4096` sin `--reasoning off`), o bien controlar `reasoning_budget` por petición sin reiniciar el servidor si se deja `--reasoning on/auto` solo en un slot o instancia dedicada.
