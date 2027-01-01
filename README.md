<p align="center">
  <img src="docs/art/cover.svg" alt="Aria / Monolith" width="100%">
</p>

<p align="center">
  <img src="docs/art/version.svg" alt="Aria v0.1.0">
  <img src="docs/art/model.svg" alt="Gemma 3 270M">
  <img src="docs/art/api.svg" alt="Duna SPIR-V">
  <img src="docs/art/os.svg" alt="Windows x64">
</p>

<p align="center">
  <strong>Motor de inferência Gemma 3 270M em AMD Polaris sobre a API pública da <a href="https://github.com/MonolithGG/duna">Duna</a>.</strong><br>
  KV cache residente em VRAM, decodificação BF16 e quantizada (Q8 / Misto / Q4) em shaders SPIR-V — sem PyTorch, llama.cpp ou ROCm na inferência.
</p>

---

## Visão geral

A **Aria** é um motor de geração de texto construído como projeto independente sobre a biblioteca **[Duna](https://github.com/MonolithGG/duna)**. O executável C++ ([`engine.cpp`](engine.cpp)) utiliza exclusivamente a API pública da Duna para alocar buffers na GPU, carregar 11 kernels SPIR-V personalizados ([`shaders/`](shaders/)) e encadear a inferência inteira em Vulkan. O frontend em Python ([`aria.py`](aria.py)) cuida apenas da preparação dos pesos, tokenização e exibição.

Na GPU de referência (**AMD Radeon RX 580 2048SP 8 GiB**, driver Vulkan `26.12.1`), o modo padrão (`mixed`) atinge **399,4 tokens/s** em geração contínua e **46/51** prefixos coincidentes com a referência FP32 em Transformers na CPU; o modo `bf16` alcança **51/51** com erro absoluto máximo de **`4,4 × 10⁻⁵`**.

---

## Desempenho e fidelidade na RX 580 2048SP (v0.1)

Geração gulosa de 129 tokens em sequência única (mediana dos 128 tokens após o primeiro, incluindo leitura de lotes e comunicação com o processo C++). Relatórios completos em [`reports/v01/aria-performance.csv`](reports/v01/aria-performance.csv), [`aria-correctness.csv`](reports/v01/aria-correctness.csv) e [`aria-validation.txt`](reports/v01/aria-validation.txt).

| Modo | Corpo / Vocab. | Geração PT-BR | Primeiro token | Pós-prompt (122 tok) | Ponta a ponta | Prefixos exatos* |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`mixed`** *(padrão)* | Q8 / Q4 + reav. BF16 | **399,4 tok/s** | `12,72 ms` | 371,5 tok/s | 384,7 tok/s | **46 / 51** |
| **`bf16`** | BF16 / BF16 | 252,8 tok/s | `16,58 ms` | 241,3 tok/s | 246,3 tok/s | **51 / 51** |
| **`q8`** | Q8 / Q8 | 379,8 tok/s | `12,43 ms` | 340,3 tok/s | 368,5 tok/s | 29 / 51 |
| **`fast`** | Q8 / Q4 direto | 421,9 tok/s | `12,52 ms` | 389,0 tok/s | 407,7 tok/s | 3 / 51 |
| **`q4`** *(experimental)* | Q4 / Q4 | **464,7 tok/s** | `11,46 ms` | 431,9 tok/s | 448,7 tok/s | 5 / 51 |

<sub>* Soma dos tokens corretos até a primeira divergência frente ao Transformers 4.55.4 (FP32 CPU) em 5 prompts de validação, incluindo um prompt de 552 tokens (`1.310.720` logits comparados em BF16; erro absoluto máximo `0,000044`, similaridade de cosseno `1,000000`). Carregamento do motor com cache pronto leva ~2 s.</sub>

---

## Início rápido

### 1. Preparar ambiente e pesos

No Windows x64 com `uv` ou Python 3.12 instalado, execute:

```powershell
.\preparar.cmd
```

O script cria `.venv/`, instala `numpy` e `tokenizers`, baixa os pesos públicos do Gemma 3 270M (se ausentes) e empacota o cache do modo `mixed`. A primeira execução em outro modo gera o respectivo cache local; depois disso tudo roda 100% offline.

### 2. Gerar texto

Abra `.\Aria.cmd` para modo interativo (mantém o modelo residente na GPU, inicia cada continuação com contexto limpo e encerra em linha vazia) ou passe o prompt via CLI:

```powershell
.\Aria.cmd "A cidade de São Paulo é" --tokens 64
.\Aria.cmd "The capital of France is" --mode bf16 --tokens 32
.\Aria.cmd --mode mixed --bench 7 --tokens 129
.\Aria.cmd --mode q4 --bench 7 --tokens 129
```

> **Nota:** o Gemma 3 270M usado aqui é o **modelo base** (treinado para continuação de texto, sem ajuste de instruções/chat).

---

## Modos de inferência

| Modo | Precisão dos pesos | Estratégia de seleção | Quando usar |
| --- | --- | --- | --- |
| `mixed` | Corpo Q8 · Vocabulário Q4 + BF16 | Seleciona 4.096 candidatos em grupos intercalados e reavalia em BF16 | **Padrão** — equilíbrio entre velocidade e fidelidade |
| `bf16` | Corpo BF16 · Vocabulário BF16 | Pesos originais acumulados em FP32 | Máxima fidelidade numérica (51/51 com a referência) |
| `q8` | Corpo Q8 · Vocabulário Q8 | Quantização simétrica por linha | Alta velocidade sem reavaliação em duas etapas |
| `fast` | Corpo Q8 · Vocabulário Q4 | Argmax direto sobre os logits aproximados | Latência mínima com menor aderência ao BF16 |
| `q4` | Corpo Q4 (blocos de 64) · Vocab. Q4 | Experimental; maior taxa em testes curtos | Exploração de largura de banda (maior divergência de texto) |

Em todos os modos, a tabela de embeddings de entrada permanece em BF16 e o motor corrige diferenças de escala entre colunas da projeção de saída.

---

## Arquitetura do motor

- **Execução 100% via Duna/Vulkan**: utiliza o dispositivo Vulkan índice `0` com exigência de `wave64` e operações de subgrupo aritméticas e de shuffle.
- **Prefill em blocos causais**: processa o prompt em blocos paralelos de 8 tokens (reduzindo o TTFT em BF16 de `259,8 ms` para `66,4 ms` no prompt de 122 tokens) e trata o restante individualmente.
- **Decodificação em lote**: gera tokens de forma autorregressiva (gulosa, sequência única) e lê IDs de volta para a CPU em lotes, interrompendo no primeiro token `EOS`.
- **KV cache residente em VRAM (janela de 32.768 tokens)**:
  - **15 camadas locais**: mantidas em buffers circulares de 520 entradas para preservar a janela deslizante de 512 durante a leitura paralela.
  - **3 camadas globais**: retêm o contexto completo.
- **Ativações em FP32**: atenção, RMSNorm e RoPE operam em FP32 para estabilidade numérica.

---

## Pesos do modelo

O modelo alvo é o [`google/gemma-3-270m`](https://huggingface.co/google/gemma-3-270m). Como o download direto requer autenticação, o script padrão usa a distribuição pública [`unsloth/gemma-3-270m`](https://huggingface.co/unsloth/gemma-3-270m/tree/edcf1fe394ee1168e7c5538afd104cfb1f7947e6) (`268.098.176` parâmetros BF16; SHA-256 testado: `abb58eb73aece5163624090d5383c59cbcdb9e9539ec84cb864f74386c4b21d5`).

Para apontar para uma cópia local autorizada (com `model.safetensors`, `tokenizer.json` e `config.json`), passe `--model`:

```powershell
.\Aria.cmd "The capital of France is" --model "C:\caminho\para\gemma-3-270m"
```

O uso dos pesos está sujeito aos [Termos do Gemma](https://ai.google.dev/gemma/terms).

---

## Estrutura do repositório

```text
├── engine.cpp            # Motor C++20 construído sobre a API pública da Duna
├── aria.py               # CLI, sessão interativa e ponte com o executável C++
├── pack.py               # Download e empacotamento dos pesos (BF16, Q8, Q4, mixed)
├── shaders/              # 11 kernels GLSL -> SPIR-V (prefill, attention, mv, rope, norm, rerank...)
├── tools/                # Compilador de shaders e scripts de benchmark/tuning (bench, sweep, tune)
├── tests/                # Validação independente contra Transformers CPU (reference.py, evaluate.py)
├── reports/              # Medições v0.1 e histórico de otimizações
└── docs/art/             # Identidade visual e badges SVG
```

---

## Testes, benchmarks e compilação

### Validação e benchmarks

Para instalar PyTorch e Transformers (opcionais, usados apenas nos testes de referência) e rodar a bateria:

```powershell
.\preparar.cmd --tests
.\.venv\Scripts\python.exe tests\reference.py
.\.venv\Scripts\python.exe tests\evaluate.py
```

Para repetir apenas o benchmark dos cinco modos (129 tokens forçados mesmo após `EOS`, gerando `reports/aria-performance.csv`):

```powershell
.\benchmark-aria.cmd
```

O teste de referência compara `262.144` logits por prompt, IDs gerados, prefixo coincidente, erro absoluto e similaridade de cosseno contra Transformers `4.55.4` em FP32 na CPU. O teste `bf16` falha se qualquer ID divergir ou se o erro absoluto máximo atingir `0,005`.

### Compilação a partir do código-fonte

A compilação requer os cabeçalhos e a biblioteca estática `duna.lib` gerados pelo repositório **[Duna](https://github.com/MonolithGG/duna)** (organizados lado a lado ou com `include/` e `out/duna.lib` no diretório pai), Visual Studio 2022 C++ x64 e `glslangValidator.exe`:

```powershell
.\build.cmd
```

O script compila os shaders em [`shaders/`](shaders/) via [`tools/shaders.py`](tools/shaders.py), gera `bin/aria.exe` vinculado a `duna.lib` e executa um benchmark rápido de fumaça se o ambiente e o modelo estiverem prontos.
