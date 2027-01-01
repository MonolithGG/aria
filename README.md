# Aria · Gemma 3 270M

Aria é um motor de geração de texto separado da biblioteca Duna. O executável C++ usa apenas a API pública de Duna para alocar buffers, carregar kernels SPIR-V e encadear operações na GPU. O Python prepara os pesos, tokeniza o texto e exibe os resultados. PyTorch e Transformers são opcionais para a validação independente.

## Início rápido

Abra **Aria.cmd** na raiz do projeto. Escreva o começo de um texto e pressione Enter. A sessão mantém o modelo na GPU, começa cada continuação com um contexto novo e termina com uma linha vazia. Este é o Gemma base, treinado para continuação. Ele pode repetir trechos e não tem o ajuste de instruções de um chatbot.

```powershell
.\Aria.cmd "A cidade de São Paulo é" --tokens 64
.\Aria.cmd "The capital of France is" --mode bf16 --tokens 32
.\Aria.cmd --mode mixed --bench 7 --tokens 129
.\Aria.cmd --mode q4 --bench 7 --tokens 129
```

O ambiente desta máquina já está pronto. Em outro computador Windows x64, extraia o ZIP e execute `.\preparar.cmd` com uv ou Python 3.12 disponível. O script instala NumPy e Tokenizers em uma pasta local, baixa o modelo público se estiver ausente e prepara o cache misto. A primeira execução de cada precisão cria o respectivo arquivo de pesos. As gerações seguintes funcionam offline. O programa usa o dispositivo Vulkan de índice zero e exige wave64 com operações de subgrupo aritméticas e de troca de dados.

## Pesos

O modelo solicitado é [google/gemma-3-270m](https://huggingface.co/google/gemma-3-270m). O download direto exigiu autenticação. Os testes usaram [unsloth/gemma-3-270m](https://huggingface.co/unsloth/gemma-3-270m/tree/edcf1fe394ee1168e7c5538afd104cfb1f7947e6), uma distribuição pública do modelo base. O peso BF16 contém 268.098.176 parâmetros. O SHA-256 do arquivo testado foi `abb58eb73aece5163624090d5383c59cbcdb9e9539ec84cb864f74386c4b21d5`. A igualdade byte a byte com o arquivo restrito do Google não foi verificada.

Os arquivos do modelo ficam fora do ZIP. Para usar diretamente uma cópia autorizada em formato Hugging Face, coloque `model.safetensors`, `tokenizer.json` e `config.json` em uma pasta e passe `--model "C:\caminho\para\a\pasta"`. A importação espera os formatos, nomes e dimensões BF16 do Gemma 3 270M. O modelo está sujeito aos [termos do Gemma](https://ai.google.dev/gemma/terms).

## Modos de inferência

| Modo | Corpo / vocabulário | Seleção |
| --- | --- | --- |
| `mixed` | Q8 / Q4 | Padrão. Reavalia 4.096 candidatos com os pesos BF16 antes da escolha |
| `bf16` | BF16 / BF16 | Preserva os pesos de origem e acumula em FP32 |
| `q8` | Q8 / Q8 | Quantização simétrica por linha |
| `fast` | Q8 / Q4 | Seleção direta sobre os valores aproximados |
| `q4` | Q4 / Q4 | Experimental. Maior taxa em testes curtos, com grande divergência de texto |

A tabela de entrada permanece BF16 em todos os modos. O motor corrige as diferenças de escala entre colunas da projeção de saída e usa blocos de 64 pesos no corpo Q4. O modo misto divide o vocabulário em grupos intercalados e mantém o melhor candidato aproximado de cada grupo. O vencedor exato pode ser descartado nessa etapa. Os valores de saída usados na comparação de similaridade são anteriores à reavaliação. Use BF16 quando a fidelidade for a prioridade.

O motor usa geração gulosa para uma sequência de cada vez. Processa o prompt em blocos causais de oito tokens e trata o restante individualmente. A geração continua autorregressiva, com leitura dos IDs pela CPU em lotes. A saída para no primeiro token EOS, ainda que o lote tenha processado posições posteriores. A janela de contexto é de 32.768 posições. O cache de chaves e valores fica na VRAM e mantém as 15 camadas locais em anéis de 520 entradas para preservar a janela de 512 durante a leitura paralela. As 3 camadas globais retêm o contexto completo. A sessão usa FP32 para ativações, atenção, RMSNorm e RoPE.

## Testes e compilação

Os comandos devem partir da raiz do projeto. Para reconstruir, compile primeiro a Duna e depois a Aria. Os binários e shaders incluídos no ZIP dispensam a compilação local para uso normal.

```powershell
.\preparar.cmd --tests
.\build.cmd --full
.\aria\build.cmd
.\.venv\Scripts\python.exe aria\tests\reference.py
.\.venv\Scripts\python.exe aria\tests\evaluate.py
```

A referência roda o Transformers 4.55.4 em FP32 na CPU com o mesmo arquivo de pesos e o mesmo tokenizador. O teste compara 262.144 valores de saída por prompt, IDs gerados, prefixo coincidente, erro absoluto e similaridade de cosseno. Há cinco prompts, incluindo um de 552 tokens. O teste BF16 falha caso os IDs divirjam ou o erro máximo alcance 0,005. Os resultados quantizados são medidos e publicados separadamente.

`benchmark-aria.cmd` repete a medição de velocidade dos cinco modos. Os testes usam geração forçada de 129 tokens mesmo após EOS para fixar a carga. O tempo até o primeiro token inclui envio dos IDs, processamento do prompt, primeira projeção de saída e leitura do primeiro ID. A velocidade de geração cobre os 128 tokens seguintes, incluindo a leitura de volta dos lotes e a comunicação do processo C++. A coluna `total_tps` inclui também o primeiro token e a conversão dos IDs de saída em texto no Python. As entradas foram tokenizadas antes da medição. Carga do modelo, conversão dos pesos, aquecimento e renderização no terminal ficam fora das taxas. Veja [resultados](../RESULTADOS.md).

A execução da Aria usa o caminho Vulkan da Duna. Os kernels nativos GCN da biblioteca continuam disponíveis para SGEMM e AXPY. A geração da Aria não chama o backend de inferência de PyTorch, llama.cpp nem ROCm.
