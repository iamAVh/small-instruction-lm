# Post-training quantisation -- size vs quality

Checkpoint: `artifacts/finetune/final`  
Validation examples: 722


| Precision | Memory | vs bf16 | Val perplexity | Quality change |
|---|---:|---:|---:|---:|
| bf16 | 156.2 MB | +0.0% | 15.60 | -- |
| int8 | 115.7 MB | -25.9% | 15.64 | +0.25% |
| int4 | 95.5 MB | -38.9% | 16.24 | +4.07% |


## Sample output at each precision

Instruction: _Give three tips for learning to cook._ (seed 7, 60 new tokens)


**bf16**

```
1) Take a knife, clean off a sharp object and cut through a small hole in the center of your mouth.   If you have a large hole in that hole, be sure not to use a kitchen knife or a tool to remove it.  
2). Make sure to cover
```


**int8**

```
1) Take a knife or spatula and stick it into the bowl and place on a baking sheet or plate to coat all the filling. 
2). 
3) Place a food bag on top of your plate and let it sit overnight.
```


**int4**

```
1) Take a knife out of a pot and use it to cut through the grime in a dish.
2) Set aside water and bring to a boil.   If necessary, use your hand to rub the grime on to a plate. 
3). Cook until the gr
```
