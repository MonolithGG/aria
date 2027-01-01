# Aria

Execute python build.py e python benchmark.py em uma GPU wave64 após mudanças no motor ou nos shaders. Valide os IDs e logits com tests/reference.py e tests/evaluate.py. Informe placa, driver, tamanho da entrada, mediana e definição de tempo. Preserve os arquivos de referência em reports/v01. Os testes do GitHub Actions verificam apenas compilação e ligação. Não publique medições de GPU sem execução em hardware.
