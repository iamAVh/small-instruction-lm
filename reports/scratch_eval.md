# Evaluation report -- `scratch`

Checkpoint: `artifacts/scratch/final`


## Quantitative

- Validation loss: **5.8460**
- Validation perplexity: **345.84**
- Validation examples: 722
- Supervised (response) tokens scored: 56,276


### Perplexity by task category

| Category | Loss | Perplexity | Response tokens |
|---|---:|---:|---:|
| brainstorming | 5.6716 | 290.49 | 7,266 |
| classification | 5.6991 | 298.58 | 3,979 |
| open_qa | 5.7191 | 304.64 | 12,078 |
| general_qa | 5.7378 | 310.38 | 13,388 |
| creative_writing | 5.9394 | 379.69 | 6,957 |
| summarization | 6.1437 | 465.78 | 6,501 |
| information_extraction | 6.1603 | 473.58 | 3,300 |
| closed_qa | 6.2768 | 532.10 | 2,807 |


## Qualitative -- held-out prompts

Decoding: `temperature=0.8`, `top_k=50`, `top_p=0.95`, `max_new_tokens=128`, `repetition_penalty=1.1`, `seed=1234`.


### open_qa

**Instruction:** Why do leaves change colour in autumn?

**Output:**

```
In addition to the same number of people are very expensive, the majority of reasons.  It has been often considered the world in the end from the most common activity that they were involved in the United States, so they are usually around these factors such as a very good to learn, while their own.  If you have been used to create a good for children, there is not.  The main difference with humans are much of people often created, and the end.  They are some of others to perform less than others, the country, but they do not only to be able to be more difficult to have a better.
```

_repeated 4-gram ratio: 0.00; distinct-token ratio: 0.72; flagged degenerate: False_


### closed_qa

**Instruction:** Based on the passage, how tall is the tower and when was it completed?

**Input:** The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is 330 metres tall and was completed in 1889 as the centrepiece of the 1889 World's Fair.

**Output:**

```
The first population is located in the United States
```

_repeated 4-gram ratio: 0.00; distinct-token ratio: 1.00; flagged degenerate: False_


### brainstorming

**Instruction:** Give me five ideas for a weekend project I could build with a Raspberry Pi.

**Output:**

```
1.	 you need a night- You should be easy to know how you are a few of your favorite to the park in the city. It's fun is that you can take on your first season, so you can also want to learn at all ages and go to make a day of the morning. Then you have something like to get a good option.
```

_repeated 4-gram ratio: 0.00; distinct-token ratio: 0.75; flagged degenerate: False_


### classification

**Instruction:** Classify each of the following as either a fruit or a vegetable: carrot, apple, spinach, banana, potato.

**Output:**

```
Wood: eggs, cat, cheese, blue
```

_repeated 4-gram ratio: 0.00; distinct-token ratio: 1.00; flagged degenerate: False_


### summarization

**Instruction:** Summarise the following paragraph in one sentence.

**Input:** Photosynthesis is the process by which green plants, algae and some bacteria convert light energy into chemical energy. During this process, carbon dioxide and water are transformed into glucose and oxygen using energy captured from sunlight by the pigment chlorophyll. The oxygen is released into the atmosphere as a by-product.

**Output:**

```
The sun has been used for the air by this idea that the natural activities that are not called red.
```

_repeated 4-gram ratio: 0.00; distinct-token ratio: 0.90; flagged degenerate: False_


### information_extraction

**Instruction:** Extract the names of the planets mentioned in this passage as a comma-separated list.

**Input:** The inner solar system contains Mercury, Venus, Earth and Mars, while the outer solar system is dominated by the gas giants Jupiter and Saturn.

**Output:**

```
South Africa
• Europe
Black Jordan
```

_repeated 4-gram ratio: 0.00; distinct-token ratio: 1.00; flagged degenerate: False_


### creative_writing

**Instruction:** Write a short poem about a lighthouse in a storm.

**Output:**

```
The book
I am a night, I am to get out of my favorite


1.
2. The kids
3. But the beach is my mind
```

_repeated 4-gram ratio: 0.00; distinct-token ratio: 0.84; flagged degenerate: False_


### general_qa

**Instruction:** What are some things to consider when adopting a rescue dog?

**Output:**

```
-�reo
- I've been an extra- A dog in a dog. It's dog, to the dog in a breed of dog, so that is important to learn about a breed that's dog!
```

_repeated 4-gram ratio: 0.00; distinct-token ratio: 0.78; flagged degenerate: False_


**Quality gate:** 8/8 prompts produced non-degenerate output.
