# Evaluation report -- `finetune`

Checkpoint: `artifacts/finetune/final`


## Quantitative

- Validation loss: **2.7462**
- Validation perplexity: **15.58**
- Validation examples: 722
- Supervised (response) tokens scored: 56,276


### Perplexity by task category

| Category | Loss | Perplexity | Response tokens |
|---|---:|---:|---:|
| information_extraction | 1.5994 | 4.95 | 3,300 |
| classification | 1.6857 | 5.40 | 3,979 |
| summarization | 1.9288 | 6.88 | 6,501 |
| closed_qa | 1.9472 | 7.01 | 2,807 |
| open_qa | 3.0653 | 21.44 | 12,078 |
| general_qa | 3.1110 | 22.44 | 13,388 |
| brainstorming | 3.1661 | 23.71 | 7,266 |
| creative_writing | 3.2881 | 26.79 | 6,957 |


## Qualitative -- held-out prompts

Decoding: `temperature=0.8`, `top_k=50`, `top_p=0.95`, `max_new_tokens=128`, `repetition_penalty=1.1`, `seed=1234`.


### open_qa

**Instruction:** Why do leaves change colour in autumn?

**Output:**

```
In the winter, leaves are shed during warmer seasons to get rid of their leaves.  From a seasonal perspective they are a good choice for keeping them moist.
```

_repeated 4-gram ratio: 0.00; distinct-token ratio: 0.93; flagged degenerate: False_


### closed_qa

**Instruction:** Based on the passage, how tall is the tower and when was it completed?

**Input:** The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is 330 metres tall and was completed in 1889 as the centrepiece of the 1889 World's Fair.

**Output:**

```
It was completed 8 September 1889.
```

_repeated 4-gram ratio: 0.00; distinct-token ratio: 1.00; flagged degenerate: False_


### brainstorming

**Instruction:** Give me five ideas for a weekend project I could build with a Raspberry Pi.

**Output:**

```
- Raspberry Pi is great for your daily tasks and to get started developing things that are easy to use.  You could try building a small computer, a small box of electronics or a kitchen appliance while you live in the city.  I could also start a project by trying out a set of inexpensive starter components such as an alarm clock, a keyboard or a microcontroller.
```

_repeated 4-gram ratio: 0.00; distinct-token ratio: 0.84; flagged degenerate: False_


### classification

**Instruction:** Classify each of the following as either a fruit or a vegetable: carrot, apple, spinach, banana, potato.

**Output:**

```
Peel (or banana) is a plant that grows in arid climates and has a large range of plants including spinach, bananas; kale can also be used to grow vegetables such as broccoli, kale are usually considered fruit.
```

_repeated 4-gram ratio: 0.00; distinct-token ratio: 0.95; flagged degenerate: False_


### summarization

**Instruction:** Summarise the following paragraph in one sentence.

**Input:** Photosynthesis is the process by which green plants, algae and some bacteria convert light energy into chemical energy. During this process, carbon dioxide and water are transformed into glucose and oxygen using energy captured from sunlight by the pigment chlorophyll. The oxygen is released into the atmosphere as a by-product.

**Output:**

```
The first step is to make sure you are using solar panels. A green plant has 2 large photovoltaic panels attached on top of it. It is important that they not disturb the environment or cause any damage.
```

_repeated 4-gram ratio: 0.00; distinct-token ratio: 0.97; flagged degenerate: False_


### information_extraction

**Instruction:** Extract the names of the planets mentioned in this passage as a comma-separated list.

**Input:** The inner solar system contains Mercury, Venus, Earth and Mars, while the outer solar system is dominated by the gas giants Jupiter and Saturn.

**Output:**

```
Mercury (Latin for "star-shaped planet"), Venus(1), Neptune are all planets with planets in their outer solar system.
```

_repeated 4-gram ratio: 0.00; distinct-token ratio: 0.94; flagged degenerate: False_


### creative_writing

**Instruction:** Write a short poem about a lighthouse in a storm.

**Output:**

```
A lighthouse in the storm is a sign of hope to get some sunshine before the sun sets on July 26, 2019
```

_repeated 4-gram ratio: 0.00; distinct-token ratio: 0.95; flagged degenerate: False_


### general_qa

**Instruction:** What are some things to consider when adopting a rescue dog?

**Output:**

```
1. You should adopt a rescue dog before you start petting a cat or kitten. It's important that you don't pet the animal from the inside. In addition, you can be a licensed professional if you have any questions about who you need help with puppy adoption. For example please contact your vet immediately so he can know what to do with your dog.
```

_repeated 4-gram ratio: 0.00; distinct-token ratio: 0.84; flagged degenerate: False_


**Quality gate:** 8/8 prompts produced non-degenerate output.
