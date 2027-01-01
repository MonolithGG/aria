from bench import run
grid=[(mode,[32,32,32,32,32,16,8]) for mode in ['q8','mixed','q4','bf16']]
grid+=[(mode,p) for mode in ['q8','mixed','bf16'] for p in [[64,64,64,64,32,8,8],[32,64,32,64,16,8,8],[32,64,32,64,32,8,16]]]
run(grid,'aria-sweep.csv',3,49)

