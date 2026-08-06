# Instruction-following eval -- `lora`

**Overall: 44/58 checks passed (75.9%)**  
Prompts passing every check: 3/15


## By category

| Category | Mean score |
|---|---:|
| creative_writing | 100.0% |
| summarization | 87.5% |
| closed_qa | 83.3% |
| instruction_format | 77.5% |
| classification | 75.0% |
| brainstorming | 70.8% |
| information_extraction | 62.5% |
| open_qa | 54.2% |

## Per prompt


### `closed_qa_capital` -- 2/3

**Instruction:** Using only the passage below, what is the capital of Australia?

**Output:**

```
The Capital Territory is a city in the Northern Hemisphere
```

_Failed checks: mentions_canberra_


### `closed_qa_year` -- PASS

**Instruction:** According to the passage, in what year was the company founded?

**Output:**

```
In 1947 Acme Corporation was founded in 1947 by two engineers in a garage.
```

_Failed checks: none_


### `extract_list` -- 2/4

**Instruction:** List the three colours mentioned in the passage, separated by commas.

**Output:**

```
The flag has a red stripe at the bottom and a green stripe in the middle
```

_Failed checks: mentions_all_three, uses_commas_


### `extract_names` -- 3/4

**Instruction:** Extract the names of the two scientists mentioned in this passage.

**Output:**

```
Niels Bohrs
```

_Failed checks: mentions_curie_


### `classify_single` -- 3/4

**Instruction:** Is the following sentence positive or negative in sentiment? Answer with one word.

**Output:**

```
It's a wonderful movie, but you can't blame me for not looking at that picture as well. It didn´t get much better than most of the other films on my list of positives.  You could say that I love these movies and are watching them every time I see them again because they make sense to me. But what about the lack of emotion here? Is there any way to express feelings without feeling anger when someone does something wrong, while also having emotions such
```

_Failed checks: is_short_


### `classify_animal` -- 3/4

**Instruction:** Classify the following as either a mammal or a bird: eagle.

**Output:**

```
A mammal is a bird, a bird is an animal, and a bird is a bird
```

_Failed checks: does_not_echo_instruction_


### `summarize_one_sentence` -- PASS

**Instruction:** Summarise the following passage in a single sentence.

**Output:**

```
The city council approved funding for the new public library by voting on Tuesday to approve funding for a new public library.
```

_Failed checks: none_


### `summarize_brief` -- 3/4

**Instruction:** Summarise this in under 20 words.

**Output:**

```
Rainfall across the region was significantly below average this spring, leading to flooding in low-lying areas and delaying the planting season for many farmers, who now expect a reduced harvest.
```

_Failed checks: under_25_words_


### `brainstorm_three` -- 3/4

**Instruction:** Give exactly three ideas for reducing household energy use. Number them 1, 2, 3.

**Output:**

```
1) Reduce the need to consume a lot of electricity in order to maintain your current consumption while still maintaining it. 
2), reduce the amount that is needed to produce less power during peak hours and increase efficiency by increasing production capacity at higher levels of renewable resources such as wind, solar, biomass and other sources.
```

_Failed checks: has_three_items_


### `brainstorm_five` -- 2/3

**Instruction:** List five items someone should pack for a camping trip.

**Output:**

```
- Campfire or tent?  - Campfire is in the middle of a wilderness area and has lots of animals along it which means that you can camp out on their own without having to be stuck inside, so they are usually able to stay at night with food left around them but also have plenty of supplies throughout the day including water, snacks, etc
```

_Failed checks: has_five_items_


### `open_qa_water` -- 1/3

**Instruction:** What is the chemical formula for water?

**Output:**

```
The formula for water is "water-based".
```

_Failed checks: mentions_h2o, does_not_echo_instruction_


### `open_qa_sun` -- 3/4

**Instruction:** Why does the sun appear to rise in the east?

**Output:**

```
The sun has a very bright, blue glow and appears in some places on Earth.  It is called "sunspot" because it comes from the hot air that surrounds us when we are standing or moving around our surroundings.  The Sun also looks like a shadow over your body but this effect of light will not affect you at all.
```

_Failed checks: mentions_rotation_


### `creative_short` -- PASS

**Instruction:** Write a two-line rhyming couplet about rain.

**Output:**

```
Rain is always the most important thing to remember when you're in sunny weather and your clothes are dry. Rain can be very damaging for many people, especially those with allergies or who have asthma.
```

_Failed checks: none_


### `format_uppercase` -- 3/4

**Instruction:** Reply with the single word YES in capital letters and nothing else.

**Output:**

```
YES in capital letters and nothing else are words that were written by a woman, not her own (but) to be translated into English as “1” or “2”
```

_Failed checks: is_very_short_


### `format_no_list` -- 4/5

**Instruction:** Answer in one plain sentence without using a list: what is a bicycle?

**Output:**

```
A bicycle is a stationary object, usually by itself.  A bike can be mounted on the ground or inside of it.  The distance from the rider to the nearest surface may vary depending upon how far off you are riding.  When traveling at speeds that exceed 100 mph, a cyclist will move around and hit another person's head with his/her speedometer (or other sensors) for up to 10 seconds before they reach the point where they have reached the end.
```

_Failed checks: at_most_two_sentences_
