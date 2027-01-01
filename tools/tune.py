from bench import run
configs=[
[32,64,32,64,16,8,8],
[32,32,32,32,16,8,16],
[32,64,32,64,32,8,16],
[32,64,32,64,16,16,16],
[64,64,64,64,16,8,16],
]
run([(mode,p) for mode in ['mixed','q4'] for p in configs],'aria-tuning.csv',5,97)
